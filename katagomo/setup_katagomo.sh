#!/usr/bin/env bash
set -euo pipefail

# Clone pinned hzyhhzy/KataGomo, apply SM 12.0 FASTCUDA & streaming evalraw patches, and build.
# Target architecture: SM 12.0 (RTX 5090 / RTX 5090 D v2).
# Usage:
#   KATAGOMO_DIR=/path/to/KataGomo ./katagomo/setup_katagomo.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KATAGOMO_DIR="${KATAGOMO_DIR:-$PWD/KataGomo}"
KATAGOMO_COMMIT="4f4b7dadc4292330cd0cc0e3bf17ef0c889c3748"
GPU_ARCH="${GPU_ARCH:-sm_120a}"
BUILD_DIR="${BUILD_DIR:-$KATAGOMO_DIR/build_fastcuda_${GPU_ARCH}}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

if [ ! -d "$KATAGOMO_DIR/.git" ]; then
  git clone https://github.com/hzyhhzy/KataGomo.git "$KATAGOMO_DIR"
fi

cd "$KATAGOMO_DIR"
git fetch origin || true
git checkout "$KATAGOMO_COMMIT"

# Apply SM 12.0 FASTCUDA, MCTS NNEvaluator opt, streaming evalraw, & U8 spatial H2D patches (fail closed on missing patch or conflict)
for pfile in \
  "$REPO_ROOT/patches/katagomo-sm120-fastcuda.patch" \
  "$REPO_ROOT/patches/katagomo-mcts-nneval-opt.patch" \
  "$REPO_ROOT/patches/katagomo-evalraw-streaming.patch" \
  "$REPO_ROOT/patches/katagomo-u8-spatial-h2d.patch"
do
  if [ ! -f "$pfile" ]; then
    echo "ERROR: Required patch file missing: $pfile" >&2
    exit 1
  fi
  if git apply --check "$pfile" 2>/dev/null; then
    git apply "$pfile"
    echo "Applied $(basename "$pfile")"
  elif git apply --reverse --check "$pfile" 2>/dev/null; then
    echo "Patch $(basename "$pfile") already applied."
  else
    echo "ERROR: Patch $(basename "$pfile") failed to apply cleanly against $(git rev-parse --short HEAD):" >&2
    git apply --check "$pfile"
    exit 1
  fi
done

COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"

# Adjust CMake CUDA gencode target cleanly (idempotent on repeat runs)
python3 - <<PY
p = "cpp/CMakeLists.txt"
with open(p, "r", encoding="utf-8") as f:
    src = f.read()
import re
target = f"-gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}"
src = re.sub(
    r'-gencode=arch=compute_[0-9a-zA-Z_]+,code=sm_[0-9a-zA-Z_]+(?:;-gencode=arch=compute_[0-9a-zA-Z_]+,code=sm_[0-9a-zA-Z_]+)*',
    target,
    src,
)
with open(p, "w", encoding="utf-8") as f:
    f.write(src)
PY

export PATH="$CUDA_HOME/bin:$PATH"
cmake -S "$KATAGOMO_DIR/cpp" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_BACKEND=FASTCUDA \
  -DNO_GIT_REVISION=1 \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
cmake --build "$BUILD_DIR" -j "$(nproc)"
echo "Built KataGomo binary: $BUILD_DIR/katago"
