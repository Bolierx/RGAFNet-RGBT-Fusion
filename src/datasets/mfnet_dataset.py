import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

from .degradations import apply_degradation

MFNET_CLASSES = [
    "unlabelled",
    "car",
    "person",
    "bike",
    "curve",
    "car_stop",
    "guardrail",
    "color_cone",
    "bump",
]

# Standard MFNet color palette (RGB)
MFNET_PALETTE = np.array(
    [
        [0, 0, 0],        # 0: unlabelled
        [64, 0, 128],     # 1: car
        [64, 64, 0],      # 2: person
        [0, 128, 192],    # 3: bike
        [0, 0, 192],      # 4: curve
        [128, 128, 0],    # 5: car_stop
        [64, 64, 128],    # 6: guardrail
        [192, 128, 128],  # 7: color_cone
        [192, 64, 0],     # 8: bump
    ],
    dtype=np.uint8,
)

RGB_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
RGB_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
TH_MEAN = torch.tensor([0.5], dtype=torch.float32).view(1, 1, 1)
TH_STD = torch.tensor([0.5], dtype=torch.float32).view(1, 1, 1)


def normalize_rgb(rgb_01: torch.Tensor, is_missing: bool = False) -> torch.Tensor:
    if is_missing:
        return torch.zeros_like(rgb_01)
    return (rgb_01 - RGB_MEAN.to(rgb_01.device)) / RGB_STD.to(rgb_01.device)


def normalize_thermal(th_01: torch.Tensor, is_missing: bool = False) -> torch.Tensor:
    if is_missing:
        return torch.zeros_like(th_01)
    return (th_01 - TH_MEAN.to(th_01.device)) / TH_STD.to(th_01.device)


def _find_split_file(root: Path, split: str) -> Optional[Path]:
    candidates = [
        root / f"{split}.txt",
        root / "splits" / f"{split}.txt",
        root / "lists" / f"{split}.txt",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _detect_layout(root: Path) -> Tuple[str, Dict[str, Path]]:
    """
    Auto-detect MFNet folder layout:
      - 'rgba': root/images/*.png (4-channel RGBA) + root/labels/*.png
      - 'split_dirs': root/(rgb|visible)/*.png + root/(thermal|ir|infrared)/*.png + root/labels/*.png
    """
    label_dir = None
    for cand in ["labels", "label", "masks", "gt"]:
        if (root / cand).is_dir():
            label_dir = root / cand
            break
    if label_dir is None:
        raise FileNotFoundError(f"Could not find labels directory inside {root}")

    rgb_dir = None
    for cand in ["rgb", "visible", "RGB", "vis"]:
        if (root / cand).is_dir():
            rgb_dir = root / cand
            break

    th_dir = None
    for cand in ["thermal", "ir", "infrared", "Thermal", "IR", "thr"]:
        if (root / cand).is_dir():
            th_dir = root / cand
            break

    if rgb_dir is not None and th_dir is not None:
        return "split_dirs", {"rgb": rgb_dir, "thermal": th_dir, "labels": label_dir}

    for cand in ["images", "image", "rgbt"]:
        if (root / cand).is_dir():
            return "rgba", {"images": root / cand, "labels": label_dir}

    raise FileNotFoundError(
        f"Unsupported MFNet directory layout under {root}. "
        f"Expected either 'images/' + 'labels/' or 'rgb/' + 'thermal/' + 'labels/'."
    )


def _resolve_image_path(folder: Path, stem: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif"]:
        p = folder / f"{stem}{ext}"
        if p.exists():
            return p
    p = folder / stem
    if p.exists():
        return p
    raise FileNotFoundError(f"Sample '{stem}' not found in {folder}")


class MFNetDataset(Dataset):
    """MFNet RGB-T Semantic Segmentation Dataset with built-in augmentation & degradation."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        img_size: Tuple[int, int] = (480, 640),
        is_train: bool = False,
        robust_aug: bool = False,
        degradation: str = "clean",
        return_raw: bool = False,
    ):
        self.root = Path(data_dir)
        # Allow nested ir_seg_dataset folder automatically
        if (self.root / "ir_seg_dataset").is_dir() and not (self.root / "labels").is_dir():
            self.root = self.root / "ir_seg_dataset"

        self.split = split
        self.img_h, self.img_w = img_size
        self.is_train = is_train
        self.robust_aug = robust_aug
        self.degradation = degradation
        self.return_raw = return_raw

        self.layout, self.dirs = _detect_layout(self.root)
        self.names = self._load_split_names(split)

    def _load_split_names(self, split: str) -> List[str]:
        split_file = _find_split_file(self.root, split)
        if split_file is not None:
            with open(split_file, "r", encoding="utf-8") as f:
                names = [line.strip() for line in f if line.strip()]
            # Normalize extension if present
            names = [Path(n).stem for n in names]
            return names

        # Fallback: derive test_day / test_night from test.txt
        if split in ("test_day", "test_night"):
            test_file = _find_split_file(self.root, "test")
            if test_file is not None:
                with open(test_file, "r", encoding="utf-8") as f:
                    all_test = [Path(line.strip()).stem for line in f if line.strip()]
                marker = "D" if split == "test_day" else "N"
                filtered = [n for n in all_test if marker in n.upper().split("_")[0]]
                if filtered:
                    return filtered

        # Final fallback: list all labels
        all_files = sorted([p.stem for p in self.dirs["labels"].glob("*.png")])
        if not all_files:
            raise RuntimeError(f"No samples found for split '{split}' in {self.root}")
        return all_files

    def __len__(self) -> int:
        return len(self.names)

    def _load_raw_pair(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lbl_path = _resolve_image_path(self.dirs["labels"], name)
        label = np.array(Image.open(lbl_path), dtype=np.int64)
        if label.ndim == 3:
            label = label[:, :, 0]

        if self.layout == "rgba":
            img_path = _resolve_image_path(self.dirs["images"], name)
            rgba = np.array(Image.open(img_path))
            if rgba.ndim != 3 or rgba.shape[2] < 4:
                raise ValueError(
                    f"Expected 4-channel RGBA image at {img_path}, got shape {rgba.shape}"
                )
            rgb = rgba[:, :, :3].astype(np.uint8)
            thermal = rgba[:, :, 3].astype(np.uint8)
        else:
            rgb_path = _resolve_image_path(self.dirs["rgb"], name)
            th_path = _resolve_image_path(self.dirs["thermal"], name)
            rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
            thermal = np.array(Image.open(th_path).convert("L"), dtype=np.uint8)

        return rgb, thermal, label

    def _train_augment(
        self, rgb_pil: Image.Image, th_pil: Image.Image, lbl_pil: Image.Image
    ) -> Tuple[Image.Image, Image.Image, Image.Image]:
        # Random horizontal flip
        if random.random() < 0.5:
            rgb_pil = TF.hflip(rgb_pil)
            th_pil = TF.hflip(th_pil)
            lbl_pil = TF.hflip(lbl_pil)

        # Random scale & crop (0.75 to 1.25)
        scale = random.uniform(0.75, 1.25)
        new_h = max(32, int(round(self.img_h * scale)))
        new_w = max(32, int(round(self.img_w * scale)))
        rgb_pil = rgb_pil.resize((new_w, new_h), Image.BILINEAR)
        th_pil = th_pil.resize((new_w, new_h), Image.BILINEAR)
        lbl_pil = lbl_pil.resize((new_w, new_h), Image.NEAREST)

        # Pad if smaller than target size
        pad_h = max(0, self.img_h - new_h)
        pad_w = max(0, self.img_w - new_w)
        if pad_h > 0 or pad_w > 0:
            rgb_pil = TF.pad(rgb_pil, [0, 0, pad_w, pad_h], fill=0)
            th_pil = TF.pad(th_pil, [0, 0, pad_w, pad_h], fill=0)
            lbl_pil = TF.pad(lbl_pil, [0, 0, pad_w, pad_h], fill=0)

        # Random crop to target size
        cur_w, cur_h = rgb_pil.size
        top = random.randint(0, cur_h - self.img_h)
        left = random.randint(0, cur_w - self.img_w)
        rgb_pil = TF.crop(rgb_pil, top, left, self.img_h, self.img_w)
        th_pil = TF.crop(th_pil, top, left, self.img_h, self.img_w)
        lbl_pil = TF.crop(lbl_pil, top, left, self.img_h, self.img_w)

        # Mild RGB photometric jitter
        if random.random() < 0.5:
            rgb_pil = ImageEnhance.Brightness(rgb_pil).enhance(random.uniform(0.75, 1.25))
            rgb_pil = ImageEnhance.Contrast(rgb_pil).enhance(random.uniform(0.8, 1.2))
            rgb_pil = ImageEnhance.Color(rgb_pil).enhance(random.uniform(0.8, 1.2))

        return rgb_pil, th_pil, lbl_pil

    def _apply_robust_train_aug(
        self, rgb_01: torch.Tensor, th_01: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Mild sensor perturbation during training for RGAFNet robustness."""
        # Mild random illumination drop + noise on RGB (p=0.20)
        if random.random() < 0.20:
            factor = random.uniform(0.35, 0.85)
            sigma = random.uniform(0.01, 0.06)
            rgb_01 = torch.clamp(rgb_01 * factor + torch.randn_like(rgb_01) * sigma, 0.0, 1.0)

        # Mild thermal sensor noise (p=0.15)
        if random.random() < 0.15:
            sigma = random.uniform(0.01, 0.05)
            th_01 = torch.clamp(th_01 + torch.randn_like(th_01) * sigma, 0.0, 1.0)

        # Mild spatial misalignment on thermal (+/- 4px, p=0.25)
        if random.random() < 0.25:
            dx = random.randint(-4, 4)
            dy = random.randint(-4, 4)
            if dx != 0 or dy != 0:
                th_01 = _shift_tensor(th_01, dx=dx, dy=dy)

        # Mild random occlusion on one modality (p=0.20)
        if random.random() < 0.20:
            target = rgb_01 if random.random() < 0.6 else th_01
            _, h, w = target.shape
            occ_h = random.randint(h // 8, h // 3)
            occ_w = random.randint(w // 8, w // 3)
            y0 = random.randint(0, h - occ_h)
            x0 = random.randint(0, w - occ_w)
            target[:, y0 : y0 + occ_h, x0 : x0 + occ_w] = 0.0

        return rgb_01, th_01

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        name = self.names[idx]
        rgb_np, th_np, lbl_np = self._load_raw_pair(name)

        rgb_pil = Image.fromarray(rgb_np)
        th_pil = Image.fromarray(th_np)
        lbl_pil = Image.fromarray(lbl_np.astype(np.uint8))

        if self.is_train:
            rgb_pil, th_pil, lbl_pil = self._train_augment(rgb_pil, th_pil, lbl_pil)
        else:
            if rgb_pil.size != (self.img_w, self.img_h):
                rgb_pil = rgb_pil.resize((self.img_w, self.img_h), Image.BILINEAR)
                th_pil = th_pil.resize((self.img_w, self.img_h), Image.BILINEAR)
                lbl_pil = lbl_pil.resize((self.img_w, self.img_h), Image.NEAREST)

        rgb_01 = torch.from_numpy(np.array(rgb_pil, dtype=np.float32) / 255.0).permute(2, 0, 1)
        th_01 = torch.from_numpy(np.array(th_pil, dtype=np.float32) / 255.0).unsqueeze(0)
        label = torch.from_numpy(np.array(lbl_pil, dtype=np.int64))
        # Clamp label indices safely to [0, 8]
        label = torch.clamp(label, 0, len(MFNET_CLASSES) - 1)

        rgb_missing = False
        th_missing = False

        if self.is_train and self.robust_aug:
            rgb_01, th_01 = self._apply_robust_train_aug(rgb_01, th_01)
        elif not self.is_train and self.degradation != "clean":
            rgb_01, th_01, rgb_missing, th_missing = apply_degradation(
                rgb_01, th_01, self.degradation, seed=10000 + idx
            )

        rgb_norm = normalize_rgb(rgb_01, is_missing=rgb_missing)
        th_norm = normalize_thermal(th_01, is_missing=th_missing)

        item = {
            "rgb": rgb_norm,
            "thermal": th_norm,
            "label": label,
            "name": name,
        }
        if self.return_raw:
            item["rgb_raw"] = rgb_01
            item["thermal_raw"] = th_01
        return item


def _shift_tensor(x: torch.Tensor, dx: int, dy: int) -> torch.Tensor:
    """Shift [C, H, W] tensor by (dx, dy) pixels with border replication."""
    c, h, w = x.shape
    out = torch.zeros_like(x)
    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    if dst_y1 > dst_y0 and dst_x1 > dst_x0:
        out[:, dst_y0:dst_y1, dst_x0:dst_x1] = x[:, src_y0:src_y1, src_x0:src_x1]
    return out


def create_synthetic_mfnet(
    output_dir: str,
    n_train: int = 16,
    n_val: int = 8,
    n_test: int = 8,
    img_size: Tuple[int, int] = (240, 320),
    seed: int = 42,
) -> None:
    """
    Generate a tiny synthetic MFNet-formatted dataset (4-channel RGBA PNG + labels + splits).
    ONLY for pipeline smoke testing! Never use synthetic data for real experiments.
    """
    rng = np.random.default_rng(seed)
    root = Path(output_dir)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    h, w = img_size

    def make_sample(stem: str, is_night: bool):
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        th = np.zeros((h, w), dtype=np.uint8)
        lbl = np.zeros((h, w), dtype=np.uint8)

        # Background sky/road gradient
        bg_val = 25 if is_night else 140
        rgb[:, :, :] = np.clip(
            bg_val + rng.integers(-15, 15, size=(h, w, 3)), 0, 255
        ).astype(np.uint8)
        th[:, :] = np.clip(60 + rng.integers(-10, 10, size=(h, w)), 0, 255).astype(np.uint8)

        # Draw synthetic objects (cars, persons, bikes, cones, bumps)
        for _ in range(rng.integers(3, 7)):
            cls_id = int(rng.integers(1, len(MFNET_CLASSES)))
            oh = int(rng.integers(h // 10, h // 3))
            ow = int(rng.integers(w // 12, w // 4))
            y0 = int(rng.integers(h // 5, h - oh))
            x0 = int(rng.integers(0, w - ow))
            lbl[y0 : y0 + oh, x0 : x0 + ow] = cls_id

            # RGB appearance (dimmer at night)
            color = MFNET_PALETTE[cls_id].astype(np.float32)
            if is_night:
                color = color * 0.25 + 15.0
            rgb[y0 : y0 + oh, x0 : x0 + ow] = np.clip(color, 0, 255).astype(np.uint8)

            # Thermal signature (persons & cars are hot regardless of night)
            heat = 215 if cls_id in (1, 2, 3) else 135
            th[y0 : y0 + oh, x0 : x0 + ow] = np.clip(
                heat + rng.integers(-12, 12, size=(oh, ow)), 0, 255
            ).astype(np.uint8)

        rgba = np.concatenate([rgb, th[:, :, None]], axis=2)
        Image.fromarray(rgba, mode="RGBA").save(root / "images" / f"{stem}.png")
        Image.fromarray(lbl, mode="L").save(root / "labels" / f"{stem}.png")

    splits = {"train": [], "val": [], "test": [], "test_day": [], "test_night": []}
    idx = 1
    for split_name, count in [("train", n_train), ("val", n_val), ("test", n_test)]:
        for i in range(count):
            is_night = (i % 2 == 1)
            suffix = "N" if is_night else "D"
            stem = f"{idx:05d}{suffix}"
            make_sample(stem, is_night=is_night)
            splits[split_name].append(stem)
            if split_name == "test":
                splits["test_night" if is_night else "test_day"].append(stem)
            idx += 1

    for split_name, names in splits.items():
        with open(root / f"{split_name}.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(names) + "\n")
