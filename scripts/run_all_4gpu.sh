#!/usr/bin/env bash
set -euo pipefail

# Full automated 3-GPU (GPUs 1, 2, 3 ONLY — GPU 0 is reserved and NEVER touched!)
# experiment pipeline for MFNet RGB-T Multi-Sensor Fusion.
# Runs all 10 models, full robustness evaluation, efficiency profiling,
# publication figure plotting, demo generation, and result packing.

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_DIR="${DATA_DIR:-data/mfnet}"
BACKBONE="${BACKBONE:-resnet34}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-12}"
NUM_WORKERS="${NUM_WORKERS:-4}"

# Allowed GPUs (strictly excluding GPU 0)
GPU_A="${GPU_A:-1}"
GPU_B="${GPU_B:-2}"
GPU_C="${GPU_C:-3}"
EVAL_GPU="${EVAL_GPU:-1}"

mkdir -p logs checkpoints results

echo "================================================================"
echo " Using GPUs: [${GPU_A}, ${GPU_B}, ${GPU_C}] (Eval GPU: ${EVAL_GPU}) | GPU 0 untouched"
echo "================================================================"

echo "================================================================"
echo " [1/6] Verifying real MFNet dataset & exporting curated demo_data"
echo "================================================================"
"${PYTHON_BIN}" scripts/download_mfnet.py --data-dir "${DATA_DIR}" --verify --export-demo

echo "================================================================"
echo " [2/6] Pre-caching ImageNet pretrained ${BACKBONE} weights (CPU, prevents multi-GPU race)"
echo "================================================================"
CUDA_VISIBLE_DEVICES="" "${PYTHON_BIN}" -c "
import torchvision.models as m
if '${BACKBONE}' == 'resnet34':
    m.resnet34(weights=m.ResNet34_Weights.DEFAULT)
else:
    m.resnet18(weights=m.ResNet18_Weights.DEFAULT)
print('Pretrained ${BACKBONE} cached successfully.')
"

run_queue_on_gpu() {
  local gpu_id="$1"
  shift
  for spec in "$@"; do
    local model_name="${spec%%:*}"
    local model_epochs="${spec##*:}"
    echo "[GPU ${gpu_id}] Starting ${model_name} (epochs=${model_epochs}, log: logs/${model_name}_train.log)"
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" train.py \
      --model "${model_name}" \
      --data-dir "${DATA_DIR}" \
      --backbone "${BACKBONE}" \
      --epochs "${model_epochs}" \
      --batch-size "${BATCH_SIZE}" \
      --num-workers "${NUM_WORKERS}" \
      --amp \
      > "logs/${model_name}_train.log" 2>&1
    echo "[GPU ${gpu_id}] Finished ${model_name}"
  done
}

echo "================================================================"
echo " [3/6] Training all 10 models in balanced queues across GPUs ${GPU_A}, ${GPU_B}, ${GPU_C}"
echo "================================================================"
# Balanced load across 3x RTX 3090 (single-stream fast models grouped with 4 jobs on GPU_A;
# heavier dual-stream models split 3+3 across GPU_B and GPU_C)
run_queue_on_gpu "${GPU_A}" \
  "rgb_only:${EPOCHS}" \
  "early_fusion:${EPOCHS}" \
  "rtfnet:${EPOCHS}" \
  "rgafnet_no_aam:${EPOCHS}" &
PID_A=$!

run_queue_on_gpu "${GPU_B}" \
  "thermal_only:${EPOCHS}" \
  "late_fusion:${EPOCHS}" \
  "rgafnet:${EPOCHS}" &
PID_B=$!

run_queue_on_gpu "${GPU_C}" \
  "mfnet:100" \
  "rgafnet_no_rgm:${EPOCHS}" \
  "rgafnet_no_moddrop:${EPOCHS}" &
PID_C=$!

FAILED=0
for pid in "${PID_A}" "${PID_B}" "${PID_C}"; do
  if ! wait "${pid}"; then
    FAILED=1
  fi
done
if [ "${FAILED}" -ne 0 ]; then
  echo "[ERROR] One or more training queues failed! Check logs/*_train.log"
  exit 1
fi
echo "[OK] All 10 models finished training across GPUs ${GPU_A}, ${GPU_B}, ${GPU_C}."

echo "================================================================"
echo " [4/6] Running Full Quantitative Evaluation on GPU ${EVAL_GPU}"
echo "================================================================"
CUDA_VISIBLE_DEVICES="${EVAL_GPU}" "${PYTHON_BIN}" evaluate.py \
  --data-dir "${DATA_DIR}" \
  --checkpoint-root checkpoints \
  --output-dir results \
  --batch-size 16 \
  --num-workers "${NUM_WORKERS}" \
  --eff-runs 50 \
  | tee logs/evaluate.log

echo "================================================================"
echo " [5/6] Generating IEEE Figures (PNG+PDF) and LaTeX Tables on GPU ${EVAL_GPU}"
echo "================================================================"
CUDA_VISIBLE_DEVICES="${EVAL_GPU}" "${PYTHON_BIN}" plot_results.py \
  --results-dir results \
  --log-dir logs \
  --data-dir "${DATA_DIR}" \
  --checkpoint-root checkpoints \
  | tee logs/plot.log

echo "================================================================"
echo " [6/6] Running Small-Sample Demo (GPU ${EVAL_GPU}) & Packing Results"
echo "================================================================"
CUDA_VISIBLE_DEVICES="${EVAL_GPU}" "${PYTHON_BIN}" demo.py \
  --demo-dir demo_data \
  --checkpoint checkpoints/rgafnet/best.pth \
  --model rgafnet \
  --degradation clean \
  --output-dir demo_outputs

CUDA_VISIBLE_DEVICES="${EVAL_GPU}" "${PYTHON_BIN}" demo.py \
  --demo-dir demo_data \
  --checkpoint checkpoints/rgafnet/best.pth \
  --model rgafnet \
  --degradation rgb_occ_25 \
  --output-dir demo_outputs

bash scripts/pack_results_for_report.sh

echo "================================================================"
echo " ALL EXPERIMENTS FINISHED! Download results_for_report.tar.gz"
echo "================================================================"
