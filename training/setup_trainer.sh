#!/usr/bin/env bash
set -euo pipefail

# Clone pinned dotb1ue/pytorch-nnue-trainer, apply VQ kmeans_init schema patch,
# install Python dependencies, and compile C++ extensions.
#
# Usage:
#   TRAINER_DIR=/path/to/pytorch-nnue-trainer CUDA_HOME=/usr/local/cuda ./training/setup_trainer.sh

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

if git apply --ignore-whitespace --check "$REPO_ROOT/patches/trainer-vq-kmeans-schema.patch" 2>/dev/null; then
  git apply --ignore-whitespace "$REPO_ROOT/patches/trainer-vq-kmeans-schema.patch"
  echo "Applied patches/trainer-vq-kmeans-schema.patch"
else
  echo "Trainer VQ patch already applied or skipped."
fi

if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
pip install --upgrade pip
pip install pybind11 accelerate configargparse pyyaml tqdm tensorboard lz4 pykeops

export CUDA_HOME
export CUDA_PATH="$CUDA_HOME"
export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

python setup.py build_ext --inplace
echo "Trainer setup complete in $TRAINER_DIR"
