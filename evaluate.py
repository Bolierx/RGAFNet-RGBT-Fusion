#!/usr/bin/env python3
"""
Comprehensive evaluation script covering:
  1. Clean test performance: Overall / Day / Night (mIoU, mIoU_fg, mAcc, PixelAcc, Per-Class IoU)
  2. Quantitative robustness under 4 degradation families (16 presets):
     - Missing Modality (RGB / Thermal outage)
     - Sensor Noise & Low-Light Attenuation
     - Temporal Desynchronization (4/8/12/16px spatial shift)
     - Local Occlusion (10/25/40% RGB, 25% Thermal, 20% Dual Non-Overlapping)
  3. Efficiency profiling: Params (M), GFLOPs, Latency (ms), FPS, Peak VRAM (MB)
"""
import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.datasets import MFNetDataset, MFNET_CLASSES, DEGRADATION_GROUPS
from src.models import build_model
from src.utils import SegmentationMeter, measure_model_efficiency


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def eval_split(
    model: torch.nn.Module,
    data_dir: str,
    split: str,
    img_size: tuple,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    degradation: str = "clean",
    num_classes: int = 9,
    use_amp: bool = True,
) -> Dict[str, object]:
    ds = MFNetDataset(
        data_dir,
        split=split,
        img_size=img_size,
        is_train=False,
        degradation=degradation,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    model.eval()
    meter = SegmentationMeter(num_classes=num_classes)
    is_cuda = device.type == "cuda"

    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        thermal = batch["thermal"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=(is_cuda and use_amp)):
            out = model(rgb, thermal)
            preds = out["logits"].argmax(dim=1)
        meter.update(preds, labels)

    return meter.compute()


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate all trained RGB-T models")
    parser.add_argument("--config", type=str, default="configs/experiments.yaml")
    parser.add_argument("--data-dir", type=str, default="data/mfnet")
    parser.add_argument("--checkpoint-root", type=str, default="checkpoints")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--models", nargs="+", default=["all"], help="Model names or 'all'")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--eff-runs", type=int, default=50, help="Timed runs for FPS profiling")
    parser.add_argument("--skip-degradations", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    use_amp = (not args.no_amp) and (device.type == "cuda")
    ckpt_root = Path(args.checkpoint_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_config_models = list(cfg["models"].keys())
    if args.models == ["all"]:
        models_to_eval = [m for m in all_config_models if (ckpt_root / m / "best.pth").exists()]
    else:
        models_to_eval = [m for m in args.models if (ckpt_root / m / "best.pth").exists()]

    if not models_to_eval:
        raise FileNotFoundError(f"No trained checkpoints found under {ckpt_root}/*/best.pth")

    print(f"[Eval] Evaluating {len(models_to_eval)} models on {device}: {models_to_eval}", flush=True)

    all_results: Dict[str, Dict[str, object]] = {}
    clean_rows = []
    per_class_rows = []
    robust_rows = []
    eff_rows = []

    all_degs = [d for grp in DEGRADATION_GROUPS.values() for d in grp]

    for m_name in models_to_eval:
        ckpt_path = ckpt_root / m_name / "best.pth"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        backbone = ckpt.get("backbone", "resnet34")
        num_classes = int(ckpt.get("num_classes", cfg["dataset"]["num_classes"]))
        img_size = tuple(ckpt.get("img_size", [cfg["dataset"]["img_height"], cfg["dataset"]["img_width"]]))

        model = build_model(m_name, num_classes=num_classes, pretrained=False, backbone=backbone)
        model.load_state_dict(ckpt["model_state"])
        model = model.to(device).eval()

        m_meta = cfg["models"].get(m_name, {})
        display_name = m_meta.get("display_name", m_name)
        fusion_level = m_meta.get("fusion_level", "Unknown")

        print(f"\n--- Evaluating {m_name} ({display_name}) @ {img_size} ---", flush=True)
        res_overall = eval_split(model, args.data_dir, "test", img_size, args.batch_size, args.num_workers, device, "clean", num_classes, use_amp)
        res_day = eval_split(model, args.data_dir, "test_day", img_size, args.batch_size, args.num_workers, device, "clean", num_classes, use_amp)
        res_night = eval_split(model, args.data_dir, "test_night", img_size, args.batch_size, args.num_workers, device, "clean", num_classes, use_amp)

        print(
            f"  Clean Overall mIoU={res_overall['mIoU']:.2f}% (mAcc={res_overall['mAcc']:.2f}%) | "
            f"Day={res_day['mIoU']:.2f}% | Night={res_night['mIoU']:.2f}%",
            flush=True,
        )

        # Efficiency profiling
        eff = measure_model_efficiency(
            model, img_size=img_size, device=device, warmup=5, runs=args.eff_runs, use_amp=use_amp
        )
        print(
            f"  Efficiency: Params={eff['params_M']}M | GFLOPs={eff['GFLOPs']} | "
            f"Latency={eff['latency_ms']}ms | FPS={eff['FPS']} | VRAM={eff['peak_mem_MB']}MB",
            flush=True,
        )

        # Robustness across all 4 degradation groups
        deg_metrics: Dict[str, Dict[str, object]] = {"clean": res_overall}
        if not args.skip_degradations:
            for deg in all_degs:
                deg_res = eval_split(
                    model, args.data_dir, "test", img_size, args.batch_size, args.num_workers, device, deg, num_classes, use_amp
                )
                deg_metrics[deg] = deg_res

        group_avgs = {}
        for g_name, g_list in DEGRADATION_GROUPS.items():
            vals = [deg_metrics[d]["mIoU"] for d in g_list if d in deg_metrics]
            group_avgs[g_name] = round(float(np.mean(vals)), 2) if vals else 0.0
        overall_robust_avg = round(float(np.mean(list(group_avgs.values()))), 2) if group_avgs else 0.0
        if not args.skip_degradations:
            print(
                f"  Robustness Avg: Missing={group_avgs['missing_modality']:.2f}% | "
                f"Noise={group_avgs['sensor_noise']:.2f}% | Desync={group_avgs['desync_shift']:.2f}% | "
                f"Occ={group_avgs['occlusion']:.2f}% | Mean={overall_robust_avg:.2f}%",
                flush=True,
            )

        all_results[m_name] = {
            "display_name": display_name,
            "category": m_meta.get("category", "other"),
            "fusion_level": fusion_level,
            "img_size": list(img_size),
            "clean": {
                "overall": res_overall,
                "day": res_day,
                "night": res_night,
            },
            "degradations": {k: {"mIoU": v["mIoU"], "mAcc": v["mAcc"]} for k, v in deg_metrics.items()},
            "group_avgs": group_avgs,
            "overall_robust_avg": overall_robust_avg,
            "efficiency": eff,
        }

        clean_rows.append(
            {
                "model": m_name,
                "display_name": display_name,
                "fusion_level": fusion_level,
                "overall_mIoU": res_overall["mIoU"],
                "overall_mIoU_fg": res_overall["mIoU_fg"],
                "overall_mAcc": res_overall["mAcc"],
                "pixel_acc": res_overall["pixel_acc"],
                "day_mIoU": res_day["mIoU"],
                "day_mAcc": res_day["mAcc"],
                "night_mIoU": res_night["mIoU"],
                "night_mAcc": res_night["mAcc"],
            }
        )

        p_row = {"model": m_name, "display_name": display_name, "mIoU": res_overall["mIoU"]}
        for cls_name in MFNET_CLASSES:
            p_row[cls_name] = res_overall["per_class_iou"].get(cls_name, 0.0)
        per_class_rows.append(p_row)

        r_row = {
            "model": m_name,
            "display_name": display_name,
            "clean": res_overall["mIoU"],
            "missing_avg": group_avgs.get("missing_modality", 0.0),
            "noise_avg": group_avgs.get("sensor_noise", 0.0),
            "desync_avg": group_avgs.get("desync_shift", 0.0),
            "occ_avg": group_avgs.get("occlusion", 0.0),
            "robust_mean": overall_robust_avg,
        }
        for d in all_degs:
            r_row[d] = deg_metrics.get(d, {}).get("mIoU", 0.0)
        robust_rows.append(r_row)

        eff_rows.append(
            {
                "model": m_name,
                "display_name": display_name,
                "fusion_level": fusion_level,
                "overall_mIoU": res_overall["mIoU"],
                "robust_mean": overall_robust_avg,
                **eff,
            }
        )

    # Save structured outputs
    with open(out_dir / "all_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    write_csv(
        out_dir / "summary_clean.csv",
        [
            "model", "display_name", "fusion_level",
            "overall_mIoU", "overall_mIoU_fg", "overall_mAcc", "pixel_acc",
            "day_mIoU", "day_mAcc", "night_mIoU", "night_mAcc",
        ],
        clean_rows,
    )
    write_csv(
        out_dir / "summary_per_class_iou.csv",
        ["model", "display_name", "mIoU"] + MFNET_CLASSES,
        per_class_rows,
    )
    write_csv(
        out_dir / "summary_robustness.csv",
        ["model", "display_name", "clean", "missing_avg", "noise_avg", "desync_avg", "occ_avg", "robust_mean"] + all_degs,
        robust_rows,
    )
    write_csv(
        out_dir / "summary_efficiency.csv",
        ["model", "display_name", "fusion_level", "overall_mIoU", "robust_mean", "params_M", "GFLOPs", "latency_ms", "FPS", "peak_mem_MB"],
        eff_rows,
    )

    print(f"\n[Done] Saved all evaluation tables to {out_dir}/", flush=True)


if __name__ == "__main__":
    main()
