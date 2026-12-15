#!/usr/bin/env bash
set -euo pipefail

# Clone pinned dotb1ue/pytorch-nnue-trainer@3aaf991, apply the hard-D4 symmetry +
# exact FP32 VQ patch (which also fixes Mix9sVQ pre-init metric schema), install
# dependencies, compile C++ extensions, and verify all patched Python files compile.
#
# Usage:
#   TRAINER_DIR=/path/to/pytorch-nnue-trainer CUDA_HOME=/usr/local/cuda bash training/setup_trainer.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINER_DIR="${TRAINER_DIR:-$PWD/pytorch-nnue-trainer}"
TRAINER_COMMIT="3aaf991"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

if [ ! -d "$TRAINER_DIR/.git" ]; then
  git clone https://github.com/dotb1ue/pytorch-nnue-trainer.git "$TRAINER_DIR"
fi

cd "$TRAINER_DIR"
git fetch origin || true
git checkout "$TRAINER_COMMIT"

PATCH_FILE="$REPO_ROOT/patches/trainer-d4-hard-symmetry.patch"
if git apply --check --ignore-whitespace "$PATCH_FILE" 2>/dev/null; then
  git apply --ignore-whitespace "$PATCH_FILE"
  echo "Applied $(basename "$PATCH_FILE")"
elif git apply --reverse --check --ignore-whitespace "$PATCH_FILE" 2>/dev/null; then
  echo "Patch already applied: $(basename "$PATCH_FILE")"
else
  echo "ERROR: Patch incompatible with $TRAINER_COMMIT: $PATCH_FILE" >&2
  exit 1
fi

if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip
pip install pybind11 accelerate configargparse pyyaml tqdm tensorboard lz4

python -m py_compile \
  train.py export.py \
  dataset/pipeline/line_encoding.py \
  model/layers/directional.py \
  model/layers/convolution.py \
  model/layers/linear.py \
  model/mixnet_components.py \
  model/mixnet.py \
  model/mixnet_vq.py \
  model/vq.py \
  model/serialization/mixnet.py \
  model/serialization/mixnet_vq.py

export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

python setup.py build_ext --inplace
echo "Trainer setup & compile verification complete in $TRAINER_DIR"
