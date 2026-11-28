#!/usr/bin/env python3
"""
Generate publication-ready figures (PNG + PDF) and ready-to-paste IEEE LaTeX tables
from results/all_metrics.json, logs/, and trained checkpoints.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml

from src.datasets import MFNetDataset, MFNET_CLASSES
from src.models import build_model
from src.utils.visualization import (
    plot_qualitative_comparison,
    plot_gate_heatmaps,
    plot_robustness_curves,
    plot_efficiency_tradeoff,
    plot_ablation_bar,
    plot_training_curves,
)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def generate_latex_tables(all_metrics: Dict[str, dict], out_path: Path) -> None:
    """Export IEEE-formatted LaTeX tables directly from real evaluation metrics."""
    main_order = ["rgb_only", "thermal_only", "early_fusion", "late_fusion", "mfnet", "rtfnet", "rgafnet"]
    ablation_order = ["rgafnet", "rgafnet_no_rgm", "rgafnet_no_aam", "rgafnet_no_moddrop"]

    lines: List[str] = []
    lines.append("% Auto-generated IEEE LaTeX tables from results/all_metrics.json\n")

    # Table 1: Main Clean & Day/Night Comparison
    lines.append("% === Table I: Main Comparison (Overall / Day / Night) ===")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Quantitative Comparison on MFNet Test Set (Overall, Day, and Night).}")
    lines.append("\\label{tab:main_comparison}")
    lines.append("\\resizebox{\\linewidth}{!}{%")
    lines.append("\\begin{tabular}{llccccc}")
    lines.append("\\toprule")
    lines.append("Method & Fusion Level & Overall mIoU & Overall mAcc & Day mIoU & Night mIoU & Params(M) \\\\")
    lines.append("\\midrule")
    for m in main_order:
        if m not in all_metrics:
            continue
        r = all_metrics[m]
        c = r["clean"]
        e = r["efficiency"]
        name = r["display_name"].replace("_", "\\_")
        if m == "rgafnet":
            name = f"\\textbf{{{name}}}"
        lines.append(
            f"{name} & {r['fusion_level']} & {c['overall']['mIoU']:.2f} & {c['overall']['mAcc']:.2f} & "
            f"{c['day']['mIoU']:.2f} & {c['night']['mIoU']:.2f} & {e['params_M']:.2f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table}\n")

    # Table 2: Robustness Comparison
    lines.append("% === Table II: Multi-Sensor Robustness Analysis ===")
    lines.append("\\begin{table*}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Quantitative Robustness Evaluation under Missing Modality, Sensor Noise, Desynchronization, and Occlusion (mIoU, \\%).}")
    lines.append("\\label{tab:robustness}")
    lines.append("\\begin{tabular}{lccccccc}")
    lines.append("\\toprule")
    lines.append("Method & Clean & RGB Miss & Th. Miss & Noise Avg & Desync Avg & Occ. Avg & Robust Mean \\\\")
    lines.append("\\midrule")
    for m in main_order:
        if m not in all_metrics:
            continue
        r = all_metrics[m]
        d = r["degradations"]
        g = r["group_avgs"]
        name = r["display_name"].replace("_", "\\_")
        if m == "rgafnet":
            name = f"\\textbf{{{name}}}"
        lines.append(
            f"{name} & {d['clean']['mIoU']:.2f} & {d.get('rgb_missing', {}).get('mIoU', 0.0):.2f} & "
            f"{d.get('thermal_missing', {}).get('mIoU', 0.0):.2f} & {g.get('sensor_noise', 0.0):.2f} & "
            f"{g.get('desync_shift', 0.0):.2f} & {g.get('occlusion', 0.0):.2f} & {r['overall_robust_avg']:.2f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table*}\n")

    # Table 3: Ablation Study
    lines.append("% === Table III: Ablation Study ===")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Ablation Study of RGAFNet Components (mIoU, \\%).}")
    lines.append("\\label{tab:ablation}")
    lines.append("\\resizebox{\\linewidth}{!}{%")
    lines.append("\\begin{tabular}{lcccccc}")
    lines.append("\\toprule")
    lines.append("Variant & Clean & Missing & Noise & Desync & Occ. & Mean \\\\")
    lines.append("\\midrule")
    for m in ablation_order:
        if m not in all_metrics:
            continue
        r = all_metrics[m]
        g = r["group_avgs"]
        name = r["display_name"].replace("_", "\\_")
        if m == "rgafnet":
            name = f"\\textbf{{{name}}}"
        lines.append(
            f"{name} & {r['clean']['overall']['mIoU']:.2f} & {g.get('missing_modality', 0.0):.2f} & "
            f"{g.get('sensor_noise', 0.0):.2f} & {g.get('desync_shift', 0.0):.2f} & "
            f"{g.get('occlusion', 0.0):.2f} & {r['overall_robust_avg']:.2f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table}\n")

    # Table 4: Efficiency Profiling
    lines.append("% === Table IV: Efficiency Comparison ===")
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\caption{Model Complexity and Inference Efficiency at 480$\\times$640 Resolution.}")
    lines.append("\\label{tab:efficiency}")
    lines.append("\\resizebox{\\linewidth}{!}{%")
    lines.append("\\begin{tabular}{lccccc}")
    lines.append("\\toprule")
    lines.append("Method & Params(M) & GFLOPs & Latency(ms) & FPS & Peak VRAM(MB) \\\\")
    lines.append("\\midrule")
    for m in main_order:
        if m not in all_metrics:
            continue
        r = all_metrics[m]
        e = r["efficiency"]
        name = r["display_name"].replace("_", "\\_")
        lines.append(
            f"{name} & {e['params_M']:.2f} & {e['GFLOPs']:.2f} & {e['latency_ms']:.2f} & "
            f"{e['FPS']:.1f} & {e['peak_mem_MB']:.1f} \\\\"
        )
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}}")
    lines.append("\\end{table}\n")

    out_path.write_text("\n".join(lines), encoding="utf-8")


@torch.no_grad()
def generate_visual_figures(
    all_metrics: Dict[str, dict],
    data_dir: str,
    ckpt_root: Path,
    fig_dir: Path,
    device: torch.device,
) -> None:
    if not Path(data_dir).exists():
        print(f"[Plot] Skipping qualitative images: {data_dir} not found.", flush=True)
        return

    # 1. Qualitative day/night comparison across key models
    vis_models = [
        m for m in ["rgb_only", "thermal_only", "early_fusion", "rtfnet", "rgafnet"]
        if (ckpt_root / m / "best.pth").exists()
    ]
    if not vis_models:
        return

    loaded_models = {}
    img_size = (480, 640)
    for m in vis_models:
        ckpt = torch.load(ckpt_root / m / "best.pth", map_location=device, weights_only=False)
        img_size = tuple(ckpt.get("img_size", [480, 640]))
        net = build_model(
            m,
            num_classes=int(ckpt.get("num_classes", 9)),
            pretrained=False,
            backbone=ckpt.get("backbone", "resnet34"),
        )
        net.load_state_dict(ckpt["model_state"])
        loaded_models[m] = net.to(device).eval()

    ds_day = MFNetDataset(data_dir, split="test_day", img_size=img_size, is_train=False, return_raw=True)
    ds_night = MFNetDataset(data_dir, split="test_night", img_size=img_size, is_train=False, return_raw=True)

    # Pick 2 day samples and 2 night samples containing the richest foreground classes
    def pick_rich_indices(ds, k=2):
        scores = []
        limit = min(len(ds), 80)
        for idx in range(limit):
            lbl = ds[idx]["label"].numpy()
            fg_classes = len(set(np.unique(lbl).tolist()) - {0})
            fg_ratio = float((lbl > 0).mean())
            scores.append((fg_classes * 10.0 + fg_ratio * 20.0, idx))
        scores.sort(reverse=True)
        chosen = [idx for _, idx in scores[:k]]
        return chosen if chosen else list(range(min(k, len(ds))))

    selected = [("Day", ds_day, i) for i in pick_rich_indices(ds_day, 2)] + [
        ("Night", ds_night, i) for i in pick_rich_indices(ds_night, 2)
    ]

    qual_rows = []
    for tag_prefix, ds, idx in selected:
        item = ds[idx]
        rgb = item["rgb"].unsqueeze(0).to(device)
        th = item["thermal"].unsqueeze(0).to(device)
        preds = {}
        for m, net in loaded_models.items():
            preds[m] = net(rgb, th)["logits"].argmax(dim=1)[0].cpu().numpy()
        qual_rows.append(
            {
                "tag": f"{tag_prefix}\n({item['name']})",
                "rgb": (item["rgb_raw"].permute(1, 2, 0).numpy() * 255).astype(np.uint8),
                "thermal": item["thermal_raw"][0].numpy(),
                "gt": item["label"].numpy(),
                "preds": preds,
            }
        )

    short_labels = {
        "rgb_only": "RGB-Only",
        "thermal_only": "Thermal-Only",
        "early_fusion": "Early-Fusion",
        "rtfnet": "RTFNet",
        "rgafnet": "RGAFNet (Ours)",
    }
    plot_qualitative_comparison(qual_rows, vis_models, short_labels, fig_dir / "fig1_qualitative_day_night")

    # 2. RGAFNet Reliability Gate Weight Heatmaps across Day / Night / Occlusion / Noise
    if "rgafnet" in loaded_models:
        rgaf = loaded_models["rgafnet"]
        day_idx = pick_rich_indices(ds_day, 1)[0]
        night_idx = pick_rich_indices(ds_night, 1)[0]

        gate_configs = [
            ("Day (Clean)", "test_day", day_idx, "clean"),
            ("Night (Clean)", "test_night", night_idx, "clean"),
            ("RGB Occlusion\n(25%)", "test_day", day_idx, "rgb_occ_25"),
            ("RGB LowLight\n+ Noise (Mid)", "test_day", day_idx, "rgb_lowlight_noise_mid"),
        ]
        gate_samples = []
        for tag, split_name, idx, deg in gate_configs:
            ds_tmp = MFNetDataset(
                data_dir, split=split_name, img_size=img_size, is_train=False, degradation=deg, return_raw=True
            )
            item = ds_tmp[min(idx, len(ds_tmp) - 1)]
            out = rgaf(
                item["rgb"].unsqueeze(0).to(device),
                item["thermal"].unsqueeze(0).to(device),
                return_gates=True,
            )
            gate_samples.append(
                {
                    "tag": tag,
                    "rgb": (item["rgb_raw"].permute(1, 2, 0).numpy() * 255).astype(np.uint8),
                    "thermal": item["thermal_raw"][0].numpy(),
                    "w_rgb": out["w_rgb"][0, 0].cpu().numpy(),
                    "w_th": out["w_th"][0, 0].cpu().numpy(),
                    "pred": out["logits"].argmax(dim=1)[0].cpu().numpy(),
                    "gt": item["label"].numpy(),
                }
            )
        plot_gate_heatmaps(gate_samples, fig_dir / "fig2_rgafnet_gate_heatmaps")


def parse_args():
    parser = argparse.ArgumentParser(description="Plot all publication figures and export LaTeX tables")
    parser.add_argument("--config", type=str, default="configs/experiments.yaml")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--log-dir", type=str, default="logs")
    parser.add_argument("--data-dir", type=str, default="data/mfnet")
    parser.add_argument("--checkpoint-root", type=str, default="checkpoints")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res_dir = Path(args.results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = res_dir / "all_metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing {metrics_path}. Run evaluate.py first.")
    with open(metrics_path, "r", encoding="utf-8") as f:
        all_metrics = json.load(f)

    model_labels = {k: v.get("display_name", k) for k, v in cfg["models"].items()}
    main_models = [
        m for m in ["rgb_only", "thermal_only", "early_fusion", "late_fusion", "mfnet", "rtfnet", "rgafnet"]
        if m in all_metrics
    ]

    # 1. Robustness 2x2 curves
    robust_data = {
        m: {k: v["mIoU"] for k, v in all_metrics[m]["degradations"].items()}
        for m in main_models
    }
    if main_models:
        plot_robustness_curves(robust_data, main_models, model_labels, fig_dir / "fig3_robustness_curves")

    # 2. Ablation bar chart
    ablation_models = [
        m for m in ["rgafnet", "rgafnet_no_rgm", "rgafnet_no_aam", "rgafnet_no_moddrop"]
        if m in all_metrics
    ]
    if len(ablation_models) >= 2:
        ab_rows = []
        for m in ablation_models:
            r = all_metrics[m]
            g = r["group_avgs"]
            ab_rows.append(
                {
                    "label": model_labels.get(m, m),
                    "Clean": r["clean"]["overall"]["mIoU"],
                    "Missing Avg": g.get("missing_modality", 0.0),
                    "Noise Avg": g.get("sensor_noise", 0.0),
                    "Desync Avg": g.get("desync_shift", 0.0),
                    "Occ Avg": g.get("occlusion", 0.0),
                }
            )
        plot_ablation_bar(ab_rows, fig_dir / "fig4_ablation_study")

    # 3. Efficiency trade-off scatter
    eff_rows = [
        {
            "model": m,
            "label": model_labels.get(m, m),
            "mIoU": all_metrics[m]["clean"]["overall"]["mIoU"],
            "FPS": all_metrics[m]["efficiency"]["FPS"],
            "params_M": all_metrics[m]["efficiency"]["params_M"],
        }
        for m in main_models
    ]
    if eff_rows:
        plot_efficiency_tradeoff(eff_rows, fig_dir / "fig5_efficiency_tradeoff")

    # 4. Training convergence curves
    log_dir = Path(args.log_dir)
    histories = {}
    for m in main_models:
        hp = log_dir / f"{m}_history.json"
        if hp.exists():
            with open(hp, "r", encoding="utf-8") as f:
                histories[m] = json.load(f)
    if histories:
        plot_training_curves(histories, model_labels, fig_dir / "fig6_training_curves")

    # 5. Qualitative & gate heatmaps
    generate_visual_figures(all_metrics, args.data_dir, Path(args.checkpoint_root), fig_dir, get_device())

    # 6. LaTeX tables
    generate_latex_tables(all_metrics, res_dir / "latex_tables.tex")

    print(f"[Done] Generated all figures in {fig_dir}/ and LaTeX tables at {res_dir / 'latex_tables.tex'}", flush=True)


if __name__ == "__main__":
    main()
