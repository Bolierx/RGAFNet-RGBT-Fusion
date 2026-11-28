"""Publication-quality visualization helpers for IEEE conference papers and PPT slides."""
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from src.datasets.mfnet_dataset import MFNET_CLASSES, MFNET_PALETTE

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 200,
        "savefig.dpi": 300,
    }
)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert [H, W] int mask to [H, W, 3] RGB image using MFNet color palette."""
    mask_clipped = np.clip(mask.astype(np.int64), 0, len(MFNET_PALETTE) - 1)
    return MFNET_PALETTE[mask_clipped]


def colorize_thermal(th_01: np.ndarray) -> np.ndarray:
    """Render single-channel thermal [H, W] in [0, 1] with inferno colormap as uint8 RGB."""
    cmap = plt.get_cmap("inferno")
    colored = cmap(np.clip(th_01, 0.0, 1.0))[:, :, :3]
    return (colored * 255).astype(np.uint8)


def save_fig_dual(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_comparison(
    rows: List[Dict[str, np.ndarray]],
    model_keys: List[str],
    model_labels: Dict[str, str],
    out_base: Path,
) -> None:
    """
    Create a multi-row qualitative grid:
    Columns: [RGB, Thermal, Ground Truth, Model 1, Model 2, ...]
    """
    n_rows = len(rows)
    col_titles = ["RGB", "Thermal", "GT"] + [model_labels.get(k, k) for k in model_keys]
    n_cols = len(col_titles)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 1.75 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r_idx, row in enumerate(rows):
        imgs = [row["rgb"], colorize_thermal(row["thermal"]), colorize_mask(row["gt"])] + [
            colorize_mask(row["preds"][k]) for k in model_keys
        ]
        for c_idx, img in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontweight="bold", pad=4)
            if c_idx == 0 and "tag" in row:
                ax.set_ylabel(row["tag"], fontsize=9, fontweight="bold")

    # Add shared MFNet legend at bottom
    handles = [
        Patch(facecolor=MFNET_PALETTE[i] / 255.0, edgecolor="gray", label=cls_name)
        for i, cls_name in enumerate(MFNET_CLASSES)
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(MFNET_CLASSES),
        bbox_to_anchor=(0.5, -0.04),
        frameon=False,
        fontsize=8.5,
    )
    plt.tight_layout(rect=[0, 0.03, 1, 1], w_pad=0.3, h_pad=0.4)
    save_fig_dual(fig, out_base)


def plot_gate_heatmaps(
    samples: List[Dict[str, np.ndarray]],
    out_base: Path,
) -> None:
    """
    Visualize RGAFNet interpretability:
    Columns: [RGB (input), Thermal (input), W_rgb map, W_th map, RGAFNet Pred, GT]
    """
    n_rows = len(samples)
    titles = [
        "RGB Input",
        "Thermal Input",
        r"RGB Reliability $W_{\mathrm{rgb}}$",
        r"Thermal Reliability $W_{\mathrm{th}}$",
        "RGAFNet Pred",
        "Ground Truth",
    ]
    fig, axes = plt.subplots(n_rows, 6, figsize=(13.2, 2.05 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    im_ref = None
    for r, item in enumerate(samples):
        axes[r, 0].imshow(item["rgb"])
        axes[r, 1].imshow(colorize_thermal(item["thermal"]))
        im_ref = axes[r, 2].imshow(item["w_rgb"], cmap="viridis", vmin=0.0, vmax=1.0)
        axes[r, 3].imshow(item["w_th"], cmap="magma", vmin=0.0, vmax=1.0)
        axes[r, 4].imshow(colorize_mask(item["pred"]))
        axes[r, 5].imshow(colorize_mask(item["gt"]))

        for c in range(6):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontweight="bold", pad=4)
        axes[r, 0].set_ylabel(item["tag"], fontsize=9, fontweight="bold")
        # Annotate mean gate weights directly on heatmaps
        axes[r, 2].text(
            6, 18, f"mean={item['w_rgb'].mean():.2f}",
            color="white", fontsize=8, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.55, pad=1.5),
        )
        axes[r, 3].text(
            6, 18, f"mean={item['w_th'].mean():.2f}",
            color="white", fontsize=8, fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.55, pad=1.5),
        )

    plt.tight_layout(w_pad=0.35, h_pad=0.45)
    if im_ref is not None:
        cbar_ax = fig.add_axes([0.99, 0.15, 0.014, 0.70])
        fig.colorbar(im_ref, cax=cbar_ax, label="Gate Weight")
    save_fig_dual(fig, out_base)


def plot_robustness_curves(
    robust_data: Dict[str, Dict[str, float]],
    model_order: List[str],
    model_labels: Dict[str, str],
    out_base: Path,
) -> None:
    """
    Plot 2x2 summary figure for all 4 degradation categories:
      (a) Missing Modality (bar chart)
      (b) RGB Low-Light + Noise severity curve
      (c) Temporal Desynchronization (4/8/12/16px shift) curve
      (d) RGB Occlusion Ratio (0/10/25/40%) curve
    """
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#17becf", "#d62728"]
    markers = ["o", "s", "^", "D", "v", "P", "*"]

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))

    # (a) Missing Modality
    ax = axes[0, 0]
    conds = ["clean", "rgb_missing", "thermal_missing"]
    x = np.arange(len(conds))
    width = 0.8 / max(len(model_order), 1)
    for i, m in enumerate(model_order):
        vals = [robust_data.get(m, {}).get(c, 0.0) for c in conds]
        lw = 1.6 if m == "rgafnet" else 0.6
        ax.bar(
            x + (i - len(model_order) / 2 + 0.5) * width,
            vals,
            width=width * 0.92,
            label=model_labels.get(m, m),
            color=palette[i % len(palette)],
            edgecolor="black" if m == "rgafnet" else "none",
            linewidth=lw,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["Clean", "RGB Missing", "Thermal Missing"])
    ax.set_ylabel("mIoU (%)")
    ax.set_title("(a) Modality Missing Robustness", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    # (b) RGB Low-Light + Noise
    ax = axes[0, 1]
    noise_keys = ["clean", "rgb_lowlight_noise_low", "rgb_lowlight_noise_mid", "rgb_lowlight_noise_high"]
    noise_x = [0, 1, 2, 3]
    for i, m in enumerate(model_order):
        vals = [robust_data.get(m, {}).get(k, 0.0) for k in noise_keys]
        lw = 2.6 if m == "rgafnet" else 1.5
        ax.plot(
            noise_x, vals,
            marker=markers[i % len(markers)],
            color=palette[i % len(palette)],
            linewidth=lw,
            markersize=7 if m == "rgafnet" else 5,
            label=model_labels.get(m, m),
        )
    ax.set_xticks(noise_x)
    ax.set_xticklabels(["Clean", "Low", "Mid", "High"])
    ax.set_xlabel("RGB Low-Light + Noise Level")
    ax.set_ylabel("mIoU (%)")
    ax.set_title("(b) Sensor Noise & Low-Light Robustness", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    # (c) Temporal Desynchronization -> Spatial Shift
    ax = axes[1, 0]
    shift_keys = ["clean", "shift_4px", "shift_8px", "shift_12px", "shift_16px"]
    shift_x = [0, 4, 8, 12, 16]
    for i, m in enumerate(model_order):
        vals = [robust_data.get(m, {}).get(k, 0.0) for k in shift_keys]
        lw = 2.6 if m == "rgafnet" else 1.5
        ax.plot(
            shift_x, vals,
            marker=markers[i % len(markers)],
            color=palette[i % len(palette)],
            linewidth=lw,
            markersize=7 if m == "rgafnet" else 5,
            label=model_labels.get(m, m),
        )
    ax.set_xticks(shift_x)
    ax.set_xlabel("Thermal-RGB Desync Shift (pixels)")
    ax.set_ylabel("mIoU (%)")
    ax.set_title("(c) Temporal Desynchronization Robustness", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    # (d) Local Occlusion
    ax = axes[1, 1]
    occ_keys = ["clean", "rgb_occ_10", "rgb_occ_25", "rgb_occ_40"]
    occ_x = [0, 10, 25, 40]
    for i, m in enumerate(model_order):
        vals = [robust_data.get(m, {}).get(k, 0.0) for k in occ_keys]
        lw = 2.6 if m == "rgafnet" else 1.5
        ax.plot(
            occ_x, vals,
            marker=markers[i % len(markers)],
            color=palette[i % len(palette)],
            linewidth=lw,
            markersize=7 if m == "rgafnet" else 5,
            label=model_labels.get(m, m),
        )
    ax.set_xticks(occ_x)
    ax.set_xlabel("RGB Occlusion Area Ratio (%)")
    ax.set_ylabel("mIoU (%)")
    ax.set_title("(d) Local Occlusion Robustness", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)

    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(labels)), bbox_to_anchor=(0.5, -0.02))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    save_fig_dual(fig, out_base)


def plot_efficiency_tradeoff(
    eff_rows: List[Dict[str, float]],
    out_base: Path,
) -> None:
    """Scatter plot of Clean mIoU (%) vs Inference FPS, bubble size proportional to Params (M)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(eff_rows), 1)))

    for idx, row in enumerate(eff_rows):
        is_ours = row["model"] == "rgafnet"
        size = max(40.0, row["params_M"] * 10.0)
        ax.scatter(
            row["FPS"],
            row["mIoU"],
            s=size,
            color="#d62728" if is_ours else colors[idx],
            edgecolors="black",
            linewidths=1.8 if is_ours else 0.9,
            alpha=0.88,
            zorder=5 if is_ours else 3,
        )
        ax.annotate(
            f"{row['label']}\n({row['params_M']:.1f}M)",
            (row["FPS"], row["mIoU"]),
            textcoords="offset points",
            xytext=(7, 5 if not is_ours else -16),
            fontsize=8,
            fontweight="bold" if is_ours else "normal",
        )

    ax.set_xlabel("Inference Speed (FPS, higher is better)")
    ax.set_ylabel("Test mIoU (%)")
    ax.set_title("Accuracy–Efficiency Trade-off on MFNet (480×640)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.45)
    plt.tight_layout()
    save_fig_dual(fig, out_base)


def plot_ablation_bar(
    ablation_rows: List[Dict[str, float]],
    out_base: Path,
) -> None:
    """Grouped bar chart comparing RGAFNet and its 3 ablations across Clean, Missing, Desync, Noise."""
    metrics = ["Clean", "Missing Avg", "Noise Avg", "Desync Avg", "Occ Avg"]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(ablation_rows), 1)
    colors = ["#d62728", "#4e79a7", "#f28e2b", "#59a14f"]

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, row in enumerate(ablation_rows):
        vals = [row[k] for k in metrics]
        bars = ax.bar(
            x + (i - len(ablation_rows) / 2 + 0.5) * width,
            vals,
            width=width * 0.9,
            label=row["label"],
            color=colors[i % len(colors)],
            edgecolor="black" if i == 0 else "none",
            linewidth=1.1,
        )
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.4,
                f"{b.get_height():.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("mIoU (%)")
    ax.set_title("Ablation Study of RGAFNet Components", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper right")
    plt.tight_layout()
    save_fig_dual(fig, out_base)


def plot_training_curves(
    histories: Dict[str, List[Dict[str, float]]],
    model_labels: Dict[str, str],
    out_base: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for m, hist in histories.items():
        if not hist:
            continue
        epochs = [h["epoch"] for h in hist]
        loss = [h["train_loss"] for h in hist]
        val_miou = [h["val_miou"] for h in hist]
        lw = 2.4 if m == "rgafnet" else 1.3
        lbl = model_labels.get(m, m)
        ax1.plot(epochs, loss, linewidth=lw, label=lbl)
        ax2.plot(epochs, val_miou, linewidth=lw, label=lbl)

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Training Loss")
    ax1.set_title("(a) Training Loss Convergence", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation mIoU (%)")
    ax2.set_title("(b) Validation mIoU Progression", fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=7.8, loc="lower right")
    plt.tight_layout()
    save_fig_dual(fig, out_base)
