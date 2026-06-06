# Hướng dẫn chạy demo trên Windows (Cursor)

Dashboard phân tích video lớp học: YOLO phát hiện người → mô hình hành vi (mặc định **M4 Video Swin-T**) → hiển thị mức độ tập trung.

---

## 1. Yêu cầu

- Windows 10/11
- Python **3.10+**
- GPU NVIDIA + CUDA (khuyến nghị; CPU chạy được nhưng rất chậm)
- Checkpoint đã có: `cache/model4/best.pth` (và các model khác nếu đổi trong UI)

---

## 2. Tạo môi trường ảo

Mở terminal tại thư mục project (ví dụ `student-concentration-har2`):

```powershell
cd C:\Users\HOAN\Downloads\student-concentration-har2
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell chặn script:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

---

## 3. Cài thư viện

**PyTorch** (chọn đúng CUDA hoặc CPU):

```powershell
# GPU CUDA 12.1 (ví dụ RTX 30/40)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121

# Hoặc chỉ CPU (chậm)
pip install torch==2.4.1 torchvision==0.19.1
```

**Các package còn lại:**

```powershell
pip install -r requirements.txt
```

Lần đầu chạy, Ultralytics sẽ tự tải `yolov8s.pt`. M3 (TimeSformer) chỉ cần khi chọn model 3 trên UI.

---

## 4. Đặt video demo

Copy file `.mp4` vào thư mục:

```
student-concentration-har2/
└── MLIC-Edu/
    ├── D01_20240223064932.mp4    ← định dạng gốc (phòng + thời gian)
    └── lop_hoc_demo.mp4          ← tên bất kỳ cũng được (nhóm "Video demo")
```

- Thư mục `MLIC-Edu/` được tạo tự động nếu chưa có.
- Không có video → danh sách trống; thêm file rồi **F5** trình duyệt (hoặc khởi động lại `app.py`).
- Thumbnail `static/thumbs/` là tùy chọn; thiếu ảnh vẫn chạy được.

**CLI demo (không dashboard)** — video bất kỳ:

```powershell
python demo.py --input "D:\path\to\video.mp4" --output demo_out.mp4 --model 4
```

---

## 5. Chạy dashboard

```powershell
cd C:\Users\HOAN\Downloads\student-concentration-har2
.\.venv\Scripts\Activate.ps1
python app.py
```

Terminal in ra:

- `Project root`
- Số file `.mp4` trong `MLIC-Edu`
- Đường checkpoint M4

Mở trình duyệt: **http://127.0.0.1:5000**

### Cách dùng giao diện

1. Chọn **M4 — Video Swin-T** (mặc định).
2. Chọn video trong danh sách bên trái.
3. (Tùy chọn) Nhập giây bắt đầu.
4. Nhấn **Phân tích** — xem stream và % tập trung bên phải.
5. **Dừng** để ngắt stream.

---

## 6. Ghi đè thư mục project (tùy chọn)

Nếu copy project sang ổ khác, không cần sửa code — path lấy từ vị trí `config.py`.

Ghi đè bằng biến môi trường:

```powershell
$env:PROJECT_ROOT = "D:\du-an\student-concentration-har2"
python app.py
```

---

## 7. Lỗi thường gặp

| Triệu chứng | Cách xử lý |
|-------------|------------|
| `Checkpoint không tìm thấy` | Kiểm tra `cache\model4\best.pth` tồn tại. UI mặc định model 4. |
| Danh sách video trống | Thêm `.mp4` vào `MLIC-Edu\`, refresh trang. |
| `No module named 'flask'` / `transformers` | `pip install -r requirements.txt` |
| CUDA out of memory | Chọn **M1** trên UI, hoặc video ngắn hơn / độ phân giải nhỏ hơn. |
| Stream lỗi / đen màn hình | Đường dẫn video có dấu lạ; thử copy vào `MLIC-Edu` với tên ASCII. |
| Chữ tiếng Việt trên video bị vuông | Bình thường khi dùng font mặc định; app vẫn chạy. Có thể copy `DejaVuSans-Bold.ttf` vào `static/fonts/`. |
| YOLO tải chậm lần đầu | Cần internet để tải `yolov8s.pt`. |
| CPU quá chậm | Dùng GPU + CUDA PyTorch đúng phiên bản. |

---

## 8. Cấu trúc path quan trọng

| Mục | Đường dẫn (tương đối project) |
|-----|--------------------------------|
| Checkpoint M4 | `cache/model4/best.pth` |
| Video dashboard | `MLIC-Edu/*.mp4` |
| Giao diện web | `templates/index.html` |
| Config | `config.py` (`ROOT` = thư mục chứa file này) |

Không cần train lại để chạy demo nếu checkpoint đã có sẵn.
