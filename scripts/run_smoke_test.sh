#!/usr/bin/env bash
set -euo pipefail

# End-to-end 1-minute smoke test using tiny synthetic data (never touches real data/mfnet or checkpoints/)
# Default to GPU 1 so GPU 0 is never touched on shared servers (ignored on CPU/Mac MPS)
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TMP_DIR=".smoke_test_tmp"

cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

echo "=== [Smoke Test] Step 1: Generating tiny synthetic MFNet dataset ==="
"${PYTHON_BIN}" scripts/download_mfnet.py \
  --data-dir "${TMP_DIR}/data" \
  --demo-dir "${TMP_DIR}/demo_data" \
  --synthetic-smoke \
  --export-demo

echo "=== [Smoke Test] Step 2: Training 5 representative models (2 epochs, 128x160, no-pretrained) ==="
for MODEL in rgb_only early_fusion mfnet rtfnet rgafnet rgafnet_no_rgm; do
  "${PYTHON_BIN}" train.py \
    --model "${MODEL}" \
    --data-dir "${TMP_DIR}/data" \
    --checkpoint-dir "${TMP_DIR}/checkpoints" \
    --log-dir "${TMP_DIR}/logs" \
    --epochs 2 \
    --batch-size 4 \
    --num-workers 0 \
    --img-height 128 \
    --img-width 160 \
    --no-pretrained \
    --no-amp
done

echo "=== [Smoke Test] Step 3: Full evaluation (Clean + 4 Degradation Groups + Efficiency) ==="
"${PYTHON_BIN}" evaluate.py \
  --data-dir "${TMP_DIR}/data" \
  --checkpoint-root "${TMP_DIR}/checkpoints" \
  --output-dir "${TMP_DIR}/results" \
  --batch-size 4 \
  --num-workers 0 \
  --eff-runs 3 \
  --no-amp

echo "=== [Smoke Test] Step 4: Plotting all figures & exporting LaTeX tables ==="
"${PYTHON_BIN}" plot_results.py \
  --results-dir "${TMP_DIR}/results" \
  --log-dir "${TMP_DIR}/logs" \
  --data-dir "${TMP_DIR}/data" \
  --checkpoint-root "${TMP_DIR}/checkpoints"

echo "=== [Smoke Test] Step 5: Running standalone Demo ==="
"${PYTHON_BIN}" demo.py \
  --demo-dir "${TMP_DIR}/demo_data" \
  --checkpoint "${TMP_DIR}/checkpoints/rgafnet/best.pth" \
  --model rgafnet \
  --degradation rgb_occ_25 \
  --output-dir "${TMP_DIR}/demo_outputs"

echo "=== [Smoke Test] Verifying generated artifacts ==="
ls -lh "${TMP_DIR}/results" "${TMP_DIR}/results/figures" "${TMP_DIR}/demo_outputs"
echo "=== [Smoke Test PASSED] All pipelines verified cleanly! ==="
