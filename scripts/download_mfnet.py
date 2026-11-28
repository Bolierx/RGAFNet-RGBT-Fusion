#!/usr/bin/env python3
"""
MFNet dataset downloader, verifier, and small-sample demo exporter.
"""
import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

# Ensure repo root is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.datasets.mfnet_dataset import MFNetDataset, create_synthetic_mfnet

KNOWN_URLS = [
    # Official project page: https://www.mi.t.u-tokyo.ac.jp/static/projects/mil_multispectral/
    # Verified Google Drive mirrors (use gdown):
    #   Folder (ir_seg_dataset.zip): https://drive.google.com/drive/folders/18BQFWRfhXzSuMloUmtiBRFrr6NSrf8Fw
    #   Single zip (MFNet):          https://drive.google.com/file/d/1ytbhoiFpkRk_iMbL0qGGa_Q6feWlCibS/view?usp=sharing
]


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    print(f"[Download] Trying {url} -> {dest}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 256
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    print(f"\r  Progress: {downloaded / (1024**2):.1f} / {total / (1024**2):.1f} MB ({pct:.1f}%)", end="", flush=True)
            print("")
        return dest.exists() and dest.stat().st_size > 10 * 1024 * 1024
    except Exception as e:
        print(f"\n[Warn] Download failed from {url}: {e}", flush=True)
        if dest.exists():
            dest.unlink()
        return False


def verify_dataset(data_dir: Path) -> bool:
    print(f"[Verify] Checking MFNet dataset under {data_dir} ...", flush=True)
    try:
        ds_train = MFNetDataset(str(data_dir), split="train", is_train=False)
        ds_val = MFNetDataset(str(data_dir), split="val", is_train=False)
        ds_test = MFNetDataset(str(data_dir), split="test", is_train=False)
        ds_day = MFNetDataset(str(data_dir), split="test_day", is_train=False)
        ds_night = MFNetDataset(str(data_dir), split="test_night", is_train=False)
    except Exception as e:
        print(f"[Verify FAILED] {e}", flush=True)
        return False

    print(
        f"  Layout detected: {ds_train.layout} | "
        f"train={len(ds_train)}, val={len(ds_val)}, test={len(ds_test)} "
        f"(day={len(ds_day)}, night={len(ds_night)})",
        flush=True,
    )

    # Check sample integrity on first 5 samples
    all_lbl_vals = set()
    for i in range(min(5, len(ds_test))):
        item = ds_test[i]
        assert item["rgb"].shape[0] == 3, f"Bad RGB shape: {item['rgb'].shape}"
        assert item["thermal"].shape[0] == 1, f"Bad Thermal shape: {item['thermal'].shape}"
        lbl = item["label"].numpy()
        all_lbl_vals.update(np.unique(lbl).tolist())

    print(f"  Sample check OK | Observed label IDs in first 5 test frames: {sorted(all_lbl_vals)}", flush=True)
    if max(all_lbl_vals) > 8 or min(all_lbl_vals) < 0:
        print("[Verify FAILED] Label values outside [0, 8]!", flush=True)
        return False

    # Ensure test_day.txt and test_night.txt exist on disk for reproducibility
    root = ds_test.root
    for split_name, ds_obj in [("test_day", ds_day), ("test_night", ds_night)]:
        sp = root / f"{split_name}.txt"
        if not sp.exists():
            sp.write_text("\n".join(ds_obj.names) + "\n", encoding="utf-8")
            print(f"  Auto-generated missing {sp}", flush=True)

    print("[Verify PASSED] MFNet dataset verification PASSED!", flush=True)
    return True


def export_demo_samples(data_dir: Path, demo_dir: Path, n_per_cond: int = 4) -> None:
    """Export curated day & night samples from real MFNet test set into demo_data/."""
    ds_day = MFNetDataset(str(data_dir), split="test_day", is_train=False)
    ds_night = MFNetDataset(str(data_dir), split="test_night", is_train=False)

    out_img = demo_dir / "images"
    out_lbl = demo_dir / "labels"
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)

    def pick_and_save(ds: MFNetDataset, count: int):
        scored = []
        for idx in range(min(len(ds), 120)):
            name = ds.names[idx]
            rgb, th, lbl = ds._load_raw_pair(name)
            fg_classes = len(set(np.unique(lbl).tolist()) - {0})
            fg_ratio = float((lbl > 0).mean())
            scored.append((fg_classes * 10.0 + fg_ratio * 20.0, name, rgb, th, lbl))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _, name, rgb, th, lbl in scored[:count]:
            rgba = np.concatenate([rgb, th[:, :, None]], axis=2)
            Image.fromarray(rgba, mode="RGBA").save(out_img / f"{name}.png")
            Image.fromarray(lbl.astype(np.uint8), mode="L").save(out_lbl / f"{name}.png")

    pick_and_save(ds_day, n_per_cond)
    pick_and_save(ds_night, n_per_cond)
    print(f"[Demo Export] Exported {n_per_cond * 2} curated day/night samples to {demo_dir}/", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Download, verify, and export demo samples for MFNet")
    parser.add_argument("--data-dir", type=str, default="data/mfnet")
    parser.add_argument("--demo-dir", type=str, default="demo_data")
    parser.add_argument("--verify", action="store_true", help="Only verify existing dataset")
    parser.add_argument("--export-demo", action="store_true", help="Export real day/night samples to demo_data/")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Generate tiny synthetic dataset for smoke test ONLY")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if args.synthetic_smoke:
        create_synthetic_mfnet(str(data_dir), n_train=16, n_val=6, n_test=6, img_size=(128, 160))
        print(f"[Synthetic] Created smoke-test synthetic MFNet dataset at {data_dir}/")
        verify_dataset(data_dir)
        if args.export_demo:
            export_demo_samples(data_dir, Path(args.demo_dir), n_per_cond=2)
        return

    if not args.verify:
        if verify_dataset(data_dir):
            print("[Info] MFNet already present and valid.")
        else:
            data_dir.mkdir(parents=True, exist_ok=True)
            zip_path = data_dir / "ir_seg_dataset.zip"
            ok = False
            for url in KNOWN_URLS:
                if download_file(url, zip_path):
                    ok = True
                    break
            if not ok:
                print(
                    "\n[Action Required] Automatic download could not reach the original university server.\n"
                    "Please download MFNet ('ir_seg_dataset.zip', ~350MB) from a mirror (e.g. RTFNet GitHub,\n"
                    "Google Drive via gdown, HuggingFace/hf-mirror, or Kaggle), extract it into:\n"
                    f"  {data_dir.resolve()}\n"
                    "Then re-run:\n"
                    f"  python scripts/download_mfnet.py --data-dir {args.data_dir} --verify --export-demo\n",
                    flush=True,
                )
                sys.exit(1)

            print(f"[Extract] Unzipping {zip_path} ...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(data_dir)
            zip_path.unlink(missing_ok=True)
            # Flatten nested ir_seg_dataset/ if present
            nested = data_dir / "ir_seg_dataset"
            if nested.is_dir():
                for child in nested.iterdir():
                    target = data_dir / child.name
                    if not target.exists():
                        shutil.move(str(child), str(target))
                shutil.rmtree(nested, ignore_errors=True)

    if not verify_dataset(data_dir):
        sys.exit(1)

    if args.export_demo:
        export_demo_samples(data_dir, Path(args.demo_dir), n_per_cond=4)


if __name__ == "__main__":
    main()
