import os
import threading
import time
import uuid
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from torchvision import transforms

from config import (
    BEHAVIOR_CLASSIFY_INTERVAL,
    CACHE_ROOT,
    DEFAULT_MODEL_ID,
    IDX_TO_CLASS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    M1,
    M2,
    M3,
    M4,
    MLIC_DIR,
    PERF_LOG_EVERY_SEC,
    PROCESS_EVERY_N_FRAMES,
    ROOT,
    STATIC_DIR,
    STREAM_WIDTH,
    THUMB_DIR,
    YOLO_IMGSZ,
)

app = Flask(
    __name__,
    template_folder=str(ROOT / "templates"),
    static_folder=str(STATIC_DIR),
)
app.json.ensure_ascii = False

CACHE_DIR = CACHE_ROOT

# Device cho behavior model và YOLO (có thể fallback CPU khi OOM)
BEHAVIOR_DEVICE: str = "cpu"
YOLO_DEVICE = "cpu"


def _resolve_devices() -> None:
    global BEHAVIOR_DEVICE, YOLO_DEVICE
    if torch.cuda.is_available():
        BEHAVIOR_DEVICE = "cuda"
        YOLO_DEVICE = 0
    else:
        BEHAVIOR_DEVICE = "cpu"
        YOLO_DEVICE = "cpu"
    print(f"[device] behavior={BEHAVIOR_DEVICE}  yolo={YOLO_DEVICE}")


_resolve_devices()

MODEL_NAMES = {
    1: "EfficientNet-B0",
    2: "EfficientNet+BiLSTM",
    3: "TimeSformer",
    4: "Video Swin-T",
}
FOCUS_COLOR_RGB   = (0, 200, 0)
UNFOCUS_COLOR_RGB = (220, 60, 0)
FOCUS_COLOR_BGR = (0, 200, 0)
UNFOCUS_COLOR_BGR = (0, 60, 220)


def _focus_state(label: str):
    if label == "normal":
        return "Tập trung", FOCUS_COLOR_RGB, FOCUS_COLOR_BGR
    return "Mất tập trung", UNFOCUS_COLOR_RGB, UNFOCUS_COLOR_BGR


_font_cache: dict = {}


def _font_candidates() -> list[Path]:
    win = os.environ.get("WINDIR", r"C:\Windows")
    return [
        ROOT / "static" / "fonts" / "DejaVuSans-Bold.ttf",
        Path(win) / "Fonts" / "arial.ttf",
        Path(win) / "Fonts" / "segoeui.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]


def _get_font(size: int):
    if size not in _font_cache:
        for path in _font_candidates():
            if path.is_file():
                try:
                    _font_cache[size] = ImageFont.truetype(str(path), size)
                    break
                except OSError:
                    continue
        if size not in _font_cache:
            _font_cache[size] = ImageFont.load_default()
    return _font_cache[size]


def _draw_label_pil(frame_bgr: np.ndarray, boxes_labels: list) -> np.ndarray:
    """Vẽ bounding box + text tiếng Việt lên frame dùng PIL."""
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    font = _get_font(15)

    for x1, y1, x2, y2, tag, color_rgb in boxes_labels:
        draw.rectangle([x1, y1, x2, y2], outline=color_rgb, width=2)
        bbox = draw.textbbox((0, 0), tag, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        ty = max(y1 - th - 6, 0)
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=color_rgb)
        draw.text((x1 + 4, ty + 3), tag, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _resize_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    if not max_width or frame.shape[1] <= max_width:
        return frame
    h, w = frame.shape[:2]
    nh = int(h * max_width / w)
    return cv2.resize(frame, (max_width, nh), interpolation=cv2.INTER_AREA)


ROOM_LABEL = {"D01": "Phòng 01", "D02": "Phòng 02", "D04": "Phòng 04"}

_model_cache: dict = {}
_yolo_model = None
_stats_lock = threading.Lock()
_stream_session = {"id": None}
_current_stats = {"active": False, "persons": {}, "overall_focus": 0.0, "frame": 0, "total": 0}


def _parse_videos():
    """Quét *.mp4 trong MLIC-Edu/ (tạo thư mục nếu chưa có)."""
    MLIC_DIR.mkdir(parents=True, exist_ok=True)
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    videos = []
    for mp4 in sorted(MLIC_DIR.glob("*.mp4")):
        stem = mp4.stem
        parts = stem.split("_", 1)
        if len(parts) == 2 and len(parts[1]) >= 12:
            room, dt = parts[0], parts[1]
            try:
                time_str = f"{dt[8:10]}:{dt[10:12]}"
                date_str = f"{dt[6:8]}/{dt[4:6]}/{dt[:4]}"
            except Exception:
                time_str = stem
                date_str = ""
            room_label = ROOM_LABEL.get(room, room)
        else:
            room = "demo"
            room_label = "Video demo"
            time_str = stem
            date_str = ""
        label = f"{room_label} — {time_str}"
        if date_str:
            label += f" ({date_str})"
        videos.append({
            "filename": mp4.name,
            "stem":     stem,
            "room":     room,
            "room_label": room_label,
            "time":     time_str,
            "date":     date_str,
            "label":    label,
            "thumb":    f"/static/thumbs/{stem}.jpg",
            "path":     str(mp4.resolve()),
        })
    return videos


def _get_yolo():
    global _yolo_model
    if _yolo_model is None:
        from ultralytics import YOLO
        _yolo_model = YOLO("yolov8s.pt")
        print(f"[YOLO] loaded yolov8s.pt | inference device={YOLO_DEVICE} | imgsz={YOLO_IMGSZ}")
    return _yolo_model


def _warmup_behavior_model(model, model_id: int, cfg: dict, device: str) -> None:
    """Forward giả để phát hiện OOM sớm."""
    seq_len = cfg.get("num_frames", cfg.get("seq_len", 16))
    with torch.no_grad():
        if model_id == 1:
            dummy = torch.zeros(1, 3, 224, 224, device=device)
        else:
            dummy = torch.zeros(1, seq_len, 3, 224, 224, device=device)
        model(dummy)


def _load_behavior_model(model_id: int):
    global BEHAVIOR_DEVICE
    configs = {1: M1, 2: M2, 3: M3, 4: M4}
    cfg = configs[model_id]
    ckpt_path = Path(cfg["checkpoint_dir"]) / "best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint không tìm thấy: {ckpt_path}")
    if model_id == 1:
        from models.model1 import Model1
        model = Model1()
    elif model_id == 2:
        from models.model2 import Model2
        model = Model2()
    elif model_id == 3:
        from models.model3 import Model3
        model = Model3()
    else:
        from models.model4 import Model4
        model = Model4()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    device = BEHAVIOR_DEVICE
    try:
        model = model.to(device)
        if device != "cpu":
            _warmup_behavior_model(model, model_id, cfg, device)
        print(f"[behavior] model {model_id} ({MODEL_NAMES[model_id]}) on {device}")
    except RuntimeError as err:
        err_msg = str(err).lower()
        if device != "cpu" and ("out of memory" in err_msg or "cuda" in err_msg):
            print("[WARN] Thiếu VRAM CUDA — behavior model fallback sang CPU")
            torch.cuda.empty_cache()
            BEHAVIOR_DEVICE = "cpu"
            model = model.cpu()
            _warmup_behavior_model(model, model_id, cfg, "cpu")
            print(f"[behavior] model {model_id} ({MODEL_NAMES[model_id]}) on cpu (fallback)")
        else:
            raise
    return model, cfg


def _get_behavior_model(model_id: int):
    if model_id not in _model_cache:
        _model_cache[model_id] = _load_behavior_model(model_id)
    return _model_cache[model_id]


def _build_transform(mean, std, img_size=224):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def _sample_uniform(buf: deque, n: int) -> list:
    frames = list(buf)
    total = len(frames)
    return [frames[int(total * i / n)] for i in range(n)]


def _run_yolo_track(yolo, frame: np.ndarray):
    """YOLO track với device CUDA; fallback CPU nếu OOM."""
    global YOLO_DEVICE
    kwargs = dict(
        persist=True, classes=[0], verbose=False,
        conf=0.20, iou=0.45, imgsz=YOLO_IMGSZ,
    )
    try:
        return yolo.track(frame, device=YOLO_DEVICE, **kwargs)
    except RuntimeError as err:
        err_msg = str(err).lower()
        if YOLO_DEVICE != "cpu" and ("out of memory" in err_msg or "cuda" in err_msg):
            print("[WARN] YOLO CUDA OOM — fallback sang CPU")
            torch.cuda.empty_cache()
            YOLO_DEVICE = "cpu"
            return yolo.track(frame, device="cpu", **kwargs)
        raise


def _parse_yolo_boxes(results, frame_shape) -> list[tuple]:
    """Trả về [(tid, x1, y1, x2, y2), ...]."""
    fh, fw = frame_shape[:2]
    dets = []
    if results[0].boxes is None or results[0].boxes.id is None:
        return dets
    boxes = results[0].boxes.xyxy.cpu().numpy()
    ids = results[0].boxes.id.cpu().numpy().astype(int)
    for box, tid in zip(boxes, ids):
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(fw, int(box[2]))
        y2 = min(fh, int(box[3]))
        dets.append((int(tid), x1, y1, x2, y2))
    return dets


class _PerfLogger:
    def __init__(self, interval_sec: float):
        self.interval = interval_sec
        self.window_start = time.perf_counter()
        self.last_log = time.perf_counter()
        self.frame_count = 0
        self.acc = {"read": 0.0, "yolo": 0.0, "preprocess": 0.0, "infer": 0.0, "draw": 0.0}

    def add(self, key: str, dt: float) -> None:
        self.acc[key] += dt

    def tick(self) -> None:
        self.frame_count += 1
        now = time.perf_counter()
        if now - self.last_log < self.interval:
            return
        elapsed = now - self.window_start
        fps = self.frame_count / elapsed if elapsed > 0 else 0.0
        n = max(self.frame_count, 1)
        print(
            f"[perf] proc_fps={fps:.1f} | "
            f"read={self.acc['read']/n*1000:.1f}ms "
            f"yolo={self.acc['yolo']/n*1000:.1f}ms "
            f"preprocess={self.acc['preprocess']/n*1000:.1f}ms "
            f"swin={self.acc['infer']/n*1000:.1f}ms "
            f"draw={self.acc['draw']/n*1000:.1f}ms "
            f"(n={self.frame_count})"
        )
        self.window_start = now
        self.last_log = now
        self.frame_count = 0
        for k in self.acc:
            self.acc[k] = 0.0


def generate_stream(video_path: str, model_id: int, session_id: str, start_sec: float = 0):
    behavior_model, cfg = _get_behavior_model(model_id)
    yolo = _get_yolo()
    mean = cfg.get("mean", IMAGENET_MEAN)
    std = cfg.get("std", IMAGENET_STD)
    seq_len = cfg.get("num_frames", cfg.get("seq_len", 16))
    transform = _build_transform(mean, std)
    perf = _PerfLogger(PERF_LOG_EVERY_SEC)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000)

    start_frame = int(start_sec * fps)
    classify_every = max(int(round(BEHAVIOR_CLASSIFY_INTERVAL * fps)), 1)

    SMOOTH_WIN = 7
    MIN_CONF = 0.60

    person_buffers = {}
    person_raw_hist = {}
    person_labels = {}
    person_history = {}
    last_yolo_detections: list[tuple] = []

    print(
        f"[stream] model={model_id} seq_len={seq_len} | "
        f"yolo every {PROCESS_EVERY_N_FRAMES} fr | classify every {classify_every} fr "
        f"({BEHAVIOR_CLASSIFY_INTERVAL}s) | stream_width={STREAM_WIDTH or 'native'}"
    )

    with _stats_lock:
        _current_stats.update({
            "active": True, "persons": {}, "overall_focus": 0.0,
            "frame": start_frame, "total": total,
        })

    try:
        frame_idx = start_frame
        rel_idx = 0
        while True:
            if _stream_session["id"] != session_id:
                break

            t0 = time.perf_counter()
            ret, frame = cap.read()
            if not ret:
                break
            perf.add("read", time.perf_counter() - t0)

            frame = _resize_frame(frame, STREAM_WIDTH)

            run_yolo = (rel_idx % PROCESS_EVERY_N_FRAMES) == 0
            if run_yolo:
                ty0 = time.perf_counter()
                results = _run_yolo_track(yolo, frame)
                last_yolo_detections = _parse_yolo_boxes(results, frame.shape)
                perf.add("yolo", time.perf_counter() - ty0)
            else:
                perf.add("yolo", 0.0)

            active_ids = set()
            boxes_labels = []
            t_pre0 = time.perf_counter()
            t_infer_acc = 0.0

            for tid, x1, y1, x2, y2 in last_yolo_detections:
                active_ids.add(tid)
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                if tid not in person_buffers:
                    person_buffers[tid] = deque(maxlen=seq_len)
                    person_raw_hist[tid] = deque(maxlen=SMOOTH_WIN)
                    person_labels[tid] = ("normal", 0.0)
                    person_history[tid] = []

                person_buffers[tid].append(
                    transform(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                )

                buf = person_buffers[tid]
                if len(buf) == seq_len and frame_idx % classify_every == 0:
                    sampled = _sample_uniform(buf, seq_len)
                    clip = torch.stack(sampled).unsqueeze(0).to(BEHAVIOR_DEVICE)
                    if model_id == 1:
                        clip = clip[:, -1]
                    ti0 = time.perf_counter()
                    with torch.no_grad():
                        logits = behavior_model(clip)
                    t_infer_acc += time.perf_counter() - ti0
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                    pred = int(probs.argmax())
                    raw_label = IDX_TO_CLASS[pred]
                    raw_conf = float(probs[pred])

                    if raw_conf >= MIN_CONF:
                        person_raw_hist[tid].append(raw_label)
                    else:
                        person_raw_hist[tid].append("normal")

                    window = list(person_raw_hist[tid])
                    smoothed = Counter(window).most_common(1)[0][0]
                    person_labels[tid] = (smoothed, raw_conf)
                    person_history[tid].append(smoothed)

                label, conf = person_labels[tid]
                state_vn, color_rgb, _ = _focus_state(label)
                tag = f"ID {tid}  {state_vn}  {conf:.0%}"
                boxes_labels.append((x1, y1, x2, y2, tag, color_rgb))

            perf.add("preprocess", time.perf_counter() - t_pre0 - t_infer_acc)
            perf.add("infer", t_infer_acc)

            td0 = time.perf_counter()
            frame = _draw_label_pil(frame, boxes_labels)
            perf.add("draw", time.perf_counter() - td0)

            if frame_idx % classify_every == 0:
                persons_stat = {}
                for tid in active_ids:
                    hist = person_history.get(tid, [])
                    lbl, conf = person_labels.get(tid, ("...", 0.0))
                    focus = hist.count("normal") / len(hist) * 100 if hist else 0.0
                    state_vn, _, _ = _focus_state(lbl)
                    persons_stat[str(tid)] = {
                        "label":    lbl,
                        "state_vn": state_vn,
                        "is_focus": lbl == "normal",
                        "conf":     round(conf * 100, 1),
                        "focus":    round(focus, 1),
                        "total":    len(hist),
                    }
                overall = (sum(p["focus"] for p in persons_stat.values()) / len(persons_stat)
                           if persons_stat else 0.0)
                with _stats_lock:
                    _current_stats.update({
                        "active": True, "persons": persons_stat,
                        "overall_focus": round(overall, 1),
                        "frame": frame_idx, "total": total,
                    })

            _, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                   + jpg.tobytes() + b"\r\n")

            perf.tick()
            frame_idx += 1
            rel_idx += 1

    except GeneratorExit:
        pass
    finally:
        cap.release()
        with _stats_lock:
            _current_stats["active"] = False


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/stream")
def stream():
    filename = request.args.get("file", "")
    model_id = int(request.args.get("model_id", DEFAULT_MODEL_ID))
    start_sec = float(request.args.get("start", 0))

    video_path = str(MLIC_DIR / filename)
    if not Path(video_path).exists():
        return "Video không tồn tại", 404

    sid = uuid.uuid4().hex
    _stream_session["id"] = sid

    return Response(
        generate_stream(video_path, model_id, sid, start_sec),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/api/stream-stats")
def stream_stats():
    with _stats_lock:
        return jsonify(dict(_current_stats))


@app.route("/api/stop", methods=["POST"])
def stop():
    _stream_session["id"] = None
    return jsonify({"ok": True})


@app.route("/api/videos")
def get_videos():
    return jsonify(_parse_videos())


@app.route("/static/<path:filename>")
def serve_static(filename):
    return send_from_directory(str(STATIC_DIR), filename)


@app.route("/cache/<path:filename>")
def serve_cache(filename):
    return send_from_directory(str(CACHE_DIR), filename)


if __name__ == "__main__":
    MLIC_DIR.mkdir(parents=True, exist_ok=True)
    n = len(list(MLIC_DIR.glob("*.mp4")))
    print(f"Project root : {ROOT}")
    print(f"Demo videos  : {MLIC_DIR} ({n} file .mp4)")
    print(f"Default model: M{DEFAULT_MODEL_ID} {MODEL_NAMES[DEFAULT_MODEL_ID]}")
    print(f"Perf tuning  : YOLO_IMGSZ={YOLO_IMGSZ} PROCESS_EVERY_N={PROCESS_EVERY_N_FRAMES} "
          f"STREAM_WIDTH={STREAM_WIDTH} CLASSIFY_INTERVAL={BEHAVIOR_CLASSIFY_INTERVAL}s")
    print("Open browser : http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
