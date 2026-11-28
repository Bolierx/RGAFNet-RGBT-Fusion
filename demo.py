#!/usr/bin/env python3
"""
Standalone lightweight Demo script for MFNet RGB-T Segmentation & RGAFNet Gate Visualization.
Runs cleanly on both GPU and CPU using small sample pairs in `demo_data/`.
"""
import argparse
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.datasets.mfnet_dataset import normalize_rgb, normalize_thermal
from src.datasets.degradations import apply_degradation
from src.models import build_model
from src.utils.visualization import colorize_mask, colorize_thermal


def load_demo_pairs(demo_dir: Path, img_size=(480, 640)):
    pairs = []
    rgba_dir = demo_dir / "images"
    rgb_dir = demo_dir / "rgb"
    th_dir = demo_dir / "thermal"
    lbl_dir = demo_dir / "labels"

    if rgba_dir.is_dir():
        for p in sorted(rgba_dir.glob("*.png")):
            rgba = np.array(Image.open(p).resize((img_size[1], img_size[0]), Image.BILINEAR))
            rgb = rgba[:, :, :3]
            th = rgba[:, :, 3]
            lbl = None
            lp = lbl_dir / p.name
            if lp.exists():
                lbl = np.array(Image.open(lp).resize((img_size[1], img_size[0]), Image.NEAREST))
            pairs.append((p.stem, rgb, th, lbl))
    elif rgb_dir.is_dir() and th_dir.is_dir():
        for p in sorted(rgb_dir.glob("*.png")):
            tp = th_dir / p.name
            if not tp.exists():
                continue
            rgb = np.array(Image.open(p).convert("RGB").resize((img_size[1], img_size[0]), Image.BILINEAR))
            th = np.array(Image.open(tp).convert("L").resize((img_size[1], img_size[0]), Image.BILINEAR))
            lbl = None
            lp = lbl_dir / p.name
            if lp.exists():
                lbl = np.array(Image.open(lp).resize((img_size[1], img_size[0]), Image.NEAREST))
            pairs.append((p.stem, rgb, th, lbl))
    else:
        raise FileNotFoundError(f"No demo images found in {demo_dir} (expected images/ or rgb/+thermal/).")
    return pairs


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Run RGB-T multi-sensor segmentation small-sample demo")
    parser.add_argument("--demo-dir", type=str, default="demo_data")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/rgafnet/best.pth")
    parser.add_argument("--model", type=str, default="rgafnet")
    parser.add_argument("--degradation", type=str, default="clean", help="Optional degradation to simulate")
    parser.add_argument("--output-dir", type=str, default="demo_outputs")
    parser.add_argument("--dummy-weights", action="store_true", help="Run pipeline without trained checkpoint")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_size = (480, 640)
    backbone = "resnet34"
    num_classes = 9

    if args.dummy_weights:
        model = build_model(args.model, num_classes=num_classes, pretrained=False, backbone=backbone)
        print(f"[Demo] Running {args.model} with random dummy weights on {device}")
    else:
        ckpt_path = Path(args.checkpoint)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Use --dummy-weights for pipeline check.")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        img_size = tuple(ckpt.get("img_size", [480, 640]))
        backbone = ckpt.get("backbone", "resnet34")
        num_classes = int(ckpt.get("num_classes", 9))
        model = build_model(args.model, num_classes=num_classes, pretrained=False, backbone=backbone)
        model.load_state_dict(ckpt["model_state"])
        print(f"[Demo] Loaded {ckpt_path} (best_val_mIoU={ckpt.get('best_val_miou', 'N/A')}) on {device}")

    model = model.to(device).eval()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = load_demo_pairs(Path(args.demo_dir), img_size=img_size)
    print(f"[Demo] Found {len(pairs)} samples in {args.demo_dir} | degradation='{args.degradation}'")

    for idx, (stem, rgb_np, th_np, lbl_np) in enumerate(pairs):
        rgb_01 = torch.from_numpy(rgb_np.astype(np.float32) / 255.0).permute(2, 0, 1)
        th_01 = torch.from_numpy(th_np.astype(np.float32) / 255.0).unsqueeze(0)
        rgb_01, th_01, rgb_miss, th_miss = apply_degradation(rgb_01, th_01, args.degradation, seed=100 + idx)

        rgb_t = normalize_rgb(rgb_01, is_missing=rgb_miss).unsqueeze(0).to(device)
        th_t = normalize_thermal(th_01, is_missing=th_miss).unsqueeze(0).to(device)

        t0 = time.perf_counter()
        if args.model.startswith("rgafnet"):
            out = model(rgb_t, th_t, return_gates=True)
        else:
            out = model(rgb_t, th_t)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        pred = out["logits"].argmax(dim=1)[0].cpu().numpy()
        has_gates = "w_rgb" in out
        n_cols = 3 + (1 if lbl_np is not None else 0) + (2 if has_gates else 0)

        fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 2.8))
        panels = [
            ("RGB Input", (rgb_01.permute(1, 2, 0).numpy() * 255).astype(np.uint8), None),
            ("Thermal Input", colorize_thermal(th_01[0].numpy()), None),
            (f"Pred ({dt_ms:.1f}ms)", colorize_mask(pred), None),
        ]
        if lbl_np is not None:
            panels.append(("Ground Truth", colorize_mask(lbl_np), None))
        if has_gates:
            panels.append(("W_rgb Gate", out["w_rgb"][0, 0].cpu().numpy(), "viridis"))
            panels.append(("W_th Gate", out["w_th"][0, 0].cpu().numpy(), "magma"))

        for ax, (title, img, cmap) in zip(axes, panels):
            if cmap:
                ax.imshow(img, cmap=cmap, vmin=0.0, vmax=1.0)
            else:
                ax.imshow(img)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.axis("off")

        plt.tight_layout()
        save_path = out_dir / f"{stem}_{args.degradation}.png"
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  -> Saved {save_path} ({dt_ms:.1f} ms)")

    print(f"[Done] Demo outputs saved to {out_dir}/")


if __name__ == "__main__":
    main()
