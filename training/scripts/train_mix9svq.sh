#!/usr/bin/env bash
set -euo pipefail

# End-to-end Stage 1 (Mix9s) -> Stage 2 (Mix9sVQ) -> .bin.lz4 export launcher.
# Usage:
#   TRAINER_DIR=/path/to/pytorch-nnue-trainer CUDA_HOME=/usr/local/cuda \
#   STAGE1_CFG=... STAGE2_CFG=... OUT_WEIGHT=... ./training/scripts/train_mix9svq.sh

: "${TRAINER_DIR:?Set TRAINER_DIR}"
: "${STAGE1_CFG:?Set STAGE1_CFG}"
: "${STAGE2_CFG:?Set STAGE2_CFG}"
: "${OUT_WEIGHT:?Set OUT_WEIGHT (output .bin.lz4 path)}"

CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

cd "$TRAINER_DIR"

echo "=== Stage 1: Mix9s (Inductor max-autotune) ==="
.venv/bin/accelerate launch --mixed_precision bf16 --num_processes 1 --num_machines 1 \
  --dynamo_backend inductor --dynamo_mode max-autotune \
  train.py -c "$STAGE1_CFG"

echo "=== Stage 2: Mix9sVQ (Inductor default) ==="
.venv/bin/accelerate launch --mixed_precision bf16 --num_processes 1 --num_machines 1 \
  --dynamo_backend inductor --dynamo_mode default \
  train.py -c "$STAGE2_CFG"

RUNDIR2=$(python3 -c "import yaml; print(yaml.safe_load(open('$STAGE2_CFG'))['rundir'])")
STAGE2_CKPT=$(ls -1 "$RUNDIR2"/ckpts/ckpt_ema*.pt | sort | tail -n 1)

echo "=== Exporting $STAGE2_CKPT -> $OUT_WEIGHT ==="
.venv/bin/python export.py \
  -c "$RUNDIR2/run_config.yaml" \
  -p "$STAGE2_CKPT" \
  -o "$OUT_WEIGHT" \
  --export_type bin-lz4 \
  --export_args "{rules: [freestyle], boardsizes: [15]}"

ls -lh "$OUT_WEIGHT"
