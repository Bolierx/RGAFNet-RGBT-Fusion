#!/usr/bin/env bash
set -euo pipefail

# Pack all lightweight results needed by the local machine to write the IEEE report & PPT.
# Usage:
#   bash scripts/pack_results_for_report.sh           # includes results/, logs/, demo_data/, demo_outputs/, best rgafnet ckpt
#   bash scripts/pack_results_for_report.sh --no-ckpt # excludes checkpoints/rgafnet/best.pth to keep archive tiny (~15MB)

INCLUDE_CKPT=1
if [ "${1:-}" = "--no-ckpt" ]; then
  INCLUDE_CKPT=0
fi

OUT_ARCHIVE="results_for_report.tar.gz"
SNAPSHOT_MD="EXPERIMENT_REPORT_SNAPSHOT.md"

echo "[Pack] Generating ${SNAPSHOT_MD} summary snapshot ..."
CUDA_VISIBLE_DEVICES="${EVAL_GPU:-1}" python3 - <<'PYEOF'
import csv
import datetime
import platform
from pathlib import Path

lines = [
    "# Experiment Results Snapshot",
    "",
    f"- Generated at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    f"- Host: {platform.node()} ({platform.system()} {platform.machine()})",
]

try:
    import torch
    lines.append(f"- PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        lines.append(f"- GPU: {torch.cuda.get_device_name(0)} x {torch.cuda.device_count()}")
except Exception:
    pass

def append_csv(title: str, path: Path):
    if not path.exists():
        return
    lines.extend(["", f"## {title}", ""])
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows:
        return
    header = rows[0]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * len(header)) + " |")
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")

append_csv("Clean Test Performance (Overall / Day / Night)", Path("results/summary_clean.csv"))
append_csv("Per-Class IoU (%)", Path("results/summary_per_class_iou.csv"))
append_csv("Robustness Summary (mIoU %)", Path("results/summary_robustness.csv"))
append_csv("Efficiency Summary", Path("results/summary_efficiency.csv"))

Path("EXPERIMENT_REPORT_SNAPSHOT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
PYEOF

ITEMS=()
for d in results logs demo_data demo_outputs "${SNAPSHOT_MD}"; do
  if [ -e "${d}" ]; then
    ITEMS+=("${d}")
  fi
done

if [ "${INCLUDE_CKPT}" -eq 1 ] && [ -f "checkpoints/rgafnet/best.pth" ]; then
  ITEMS+=("checkpoints/rgafnet/best.pth")
fi

if [ "${#ITEMS[@]}" -eq 0 ]; then
  echo "[ERROR] Nothing to pack! Run evaluate.py first."
  exit 1
fi

tar -czf "${OUT_ARCHIVE}" "${ITEMS[@]}"
echo "[Done] Created ${OUT_ARCHIVE} ($(du -h "${OUT_ARCHIVE}" | cut -f1))"
echo "Included paths:"
printf "  - %s\n" "${ITEMS[@]}"
