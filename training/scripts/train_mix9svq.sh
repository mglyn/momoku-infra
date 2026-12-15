#!/usr/bin/env bash
set -euo pipefail

# End-to-end Stage 1 (Mix9s) -> Stage 2 (Mix9sVQ) -> .bin.lz4 export launcher.
# Supports both single-GPU (NUM_PROCESSES=1) and multi-GPU DDP (e.g. NUM_PROCESSES=4).
#
# Usage:
#   TRAINER_DIR=/path/to/pytorch-nnue-trainer NUM_PROCESSES=4 \
#   STAGE1_CFG=... STAGE2_CFG=... OUT_WEIGHT=... bash training/scripts/train_mix9svq.sh

: "${TRAINER_DIR:?Set TRAINER_DIR}"
: "${STAGE1_CFG:?Set STAGE1_CFG}"
: "${STAGE2_CFG:?Set STAGE2_CFG}"
: "${OUT_WEIGHT:?Set OUT_WEIGHT (output .bin.lz4 path)}"

# Resolve all caller-supplied paths to absolute paths BEFORE changing directories
STAGE1_CFG="$(realpath "$STAGE1_CFG")"
STAGE2_CFG="$(realpath "$STAGE2_CFG")"
OUT_WEIGHT="$(realpath -m "$OUT_WEIGHT")"
TRAINER_DIR="$(realpath "$TRAINER_DIR")"

NUM_PROCESSES="${NUM_PROCESSES:-1}"
DYNAMO_BACKEND="${DYNAMO_BACKEND:-inductor}"
STAGE1_DYNAMO_MODE="${STAGE1_DYNAMO_MODE:-max-autotune}"
STAGE2_DYNAMO_MODE="${STAGE2_DYNAMO_MODE:-default}"
RESUME_STAGE2="${RESUME_STAGE2:-0}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

cd "$TRAINER_DIR"
VENV_PY="$TRAINER_DIR/.venv/bin/python"
VENV_ACC="$TRAINER_DIR/.venv/bin/accelerate"

find_latest_ema_ckpt() {
  local rundir="$1"
  local model_prefix="$2"
  "$VENV_PY" - "$rundir" "$model_prefix" <<'PY'
import glob, os, re, sys
rundir, prefix = sys.argv[1], sys.argv[2]
pattern = os.path.join(rundir, "ckpts", f"ckpt_ema*_{prefix}_*.pt")
cands = glob.glob(pattern)
if not cands:
    raise SystemExit(f"ERROR: No EMA checkpoint matching {pattern}")
def iter_key(path):
    m = re.search(r"_(\d+)\.pt$", os.path.basename(path))
    if not m:
        raise SystemExit(f"ERROR: Cannot parse iteration from checkpoint filename: {path}")
    return int(m.group(1))
cands.sort(key=iter_key)
print(cands[-1])
PY
}

echo "=== Stage 1: Mix9s (num_processes=${NUM_PROCESSES}, backend=${DYNAMO_BACKEND}/${STAGE1_DYNAMO_MODE}) ==="
"$VENV_ACC" launch --mixed_precision bf16 \
  --num_processes "$NUM_PROCESSES" --num_machines 1 \
  --dynamo_backend "$DYNAMO_BACKEND" --dynamo_mode "$STAGE1_DYNAMO_MODE" \
  train.py -c "$STAGE1_CFG"

RUNDIR1=$("$VENV_PY" -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['rundir'])" "$STAGE1_CFG")
STAGE1_CKPT="$(find_latest_ema_ckpt "$RUNDIR1" "mix9s")"
echo "=== Stage 1 latest EMA checkpoint: $STAGE1_CKPT ==="

RUNDIR2=$("$VENV_PY" -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['rundir'])" "$STAGE2_CFG")
if [ "$RESUME_STAGE2" != "1" ] && ls "$RUNDIR2"/state_*.pt >/dev/null 2>&1; then
  echo "ERROR: Stage 2 rundir '$RUNDIR2' already contains state_*.pt (which overrides --load_from)." >&2
  echo "       Use a fresh rundir or set RESUME_STAGE2=1 explicitly." >&2
  exit 1
fi

echo "=== Stage 2: Mix9sVQ (num_processes=${NUM_PROCESSES}, backend=${DYNAMO_BACKEND}/${STAGE2_DYNAMO_MODE}) ==="
"$VENV_ACC" launch --mixed_precision bf16 \
  --num_processes "$NUM_PROCESSES" --num_machines 1 \
  --dynamo_backend "$DYNAMO_BACKEND" --dynamo_mode "$STAGE2_DYNAMO_MODE" \
  train.py -c "$STAGE2_CFG" --load_from "$STAGE1_CKPT"

STAGE2_CKPT="$(find_latest_ema_ckpt "$RUNDIR2" "mix9svq")"
echo "=== Exporting $STAGE2_CKPT -> $OUT_WEIGHT ==="
"$VENV_PY" export.py \
  -c "$RUNDIR2/run_config.yaml" \
  -p "$STAGE2_CKPT" \
  -o "$OUT_WEIGHT" \
  --export_type bin-lz4 \
  --export_args "{rules: [freestyle], boardsizes: [15]}"

ls -lh "$OUT_WEIGHT"
