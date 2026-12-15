#!/usr/bin/env bash
set -euo pipefail

# End-to-end Stage 1 (Mix9s) -> Stage 2 (Mix9sVQ) -> .bin.lz4 export launcher.
# Supports both single-GPU (NUM_PROCESSES=1) and multi-GPU DDP (e.g. NUM_PROCESSES=4).
#
# Usage:
#   TRAINER_DIR=/path/to/pytorch-nnue-trainer NUM_PROCESSES=4 \
#   STAGE1_CFG=... STAGE2_CFG=... OUT_WEIGHT=... ./training/scripts/train_mix9svq.sh

: "${TRAINER_DIR:?Set TRAINER_DIR}"
: "${STAGE1_CFG:?Set STAGE1_CFG}"
: "${STAGE2_CFG:?Set STAGE2_CFG}"
: "${OUT_WEIGHT:?Set OUT_WEIGHT (output .bin.lz4 path)}"

NUM_PROCESSES="${NUM_PROCESSES:-1}"
DYNAMO_BACKEND="${DYNAMO_BACKEND:-inductor}"
STAGE1_DYNAMO_MODE="${STAGE1_DYNAMO_MODE:-max-autotune}"
STAGE2_DYNAMO_MODE="${STAGE2_DYNAMO_MODE:-default}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

cd "$TRAINER_DIR"

echo "=== Stage 1: Mix9s (num_processes=${NUM_PROCESSES}, backend=${DYNAMO_BACKEND}/${STAGE1_DYNAMO_MODE}) ==="
.venv/bin/accelerate launch --mixed_precision bf16 \
  --num_processes "$NUM_PROCESSES" --num_machines 1 \
  --dynamo_backend "$DYNAMO_BACKEND" --dynamo_mode "$STAGE1_DYNAMO_MODE" \
  train.py -c "$STAGE1_CFG"

RUNDIR1=$(python3 -c "import yaml; print(yaml.safe_load(open('$STAGE1_CFG'))['rundir'])")
STAGE1_CKPT=$(ls -1 "$RUNDIR1"/ckpts/ckpt_ema*.pt | sort | tail -n 1)
echo "=== Stage 1 latest EMA checkpoint: $STAGE1_CKPT ==="

echo "=== Stage 2: Mix9sVQ (num_processes=${NUM_PROCESSES}, backend=${DYNAMO_BACKEND}/${STAGE2_DYNAMO_MODE}) ==="
.venv/bin/accelerate launch --mixed_precision bf16 \
  --num_processes "$NUM_PROCESSES" --num_machines 1 \
  --dynamo_backend "$DYNAMO_BACKEND" --dynamo_mode "$STAGE2_DYNAMO_MODE" \
  train.py -c "$STAGE2_CFG" --load_from "$STAGE1_CKPT"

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
