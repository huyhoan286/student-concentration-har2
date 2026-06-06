from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import CLASS_TO_IDX, FRAME_CACHE_DIR, M2


def get_transforms(split: str):
    img_size = M2["img_size"]
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size + 32, img_size + 32)),
            transforms.RandomCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


class ClipDataset(Dataset):
    """Mỗi item là chuỗi T frame của 1 video → label."""

    def __init__(self, split_entries: list, split: str):
        self.transform = get_transforms(split)
        self.seq_len   = M2["seq_len"]
        self.clips     = []
        for video_id, cls in split_entries:
            frame_dir = FRAME_CACHE_DIR / cls / video_id
            frames    = sorted(frame_dir.glob("*.jpg"))
            if frames:
                self.clips.append((frames, CLASS_TO_IDX[cls]))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        frames, label = self.clips[idx]
        frames = frames[: self.seq_len]
        imgs   = [self.transform(Image.open(f).convert("RGB")) for f in frames]
        # pad nếu video có ít frame hơn seq_len
        while len(imgs) < self.seq_len:
            imgs.append(imgs[-1])
        return torch.stack(imgs), label   # [T, C, H, W]
