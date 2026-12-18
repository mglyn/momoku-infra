#!/usr/bin/env bash
set -euo pipefail

# Clone pinned hzyhhzy/KataGomo, apply FlashKataGomo patch, and compile FASTCUDA.
# Usage:
#   GPU_ARCH=sm_120a KATAGOMO_DIR=/path/to/KataGomo ./katagomo/setup_katagomo.sh
#   GPU_ARCH=sm_80   KATAGOMO_DIR=/path/to/KataGomo ./katagomo/setup_katagomo.sh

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

# If this checkout previously ran an SM 8.0 (A100) build, strip ONLY the two known inline SM 8.0
# edits from fastcuda_kernels.cu before patch verification so reverse-check stays idempotent on
# repeat sm_80 builds and sm_80 <-> sm_120a rebuilds (while still failing closed on real conflicts).
if [ -f "cpp/neuralnet/fastcuda_kernels.cu" ]; then
  python3 - <<'PY'
p = "cpp/neuralnet/fastcuda_kernels.cu"
with open(p, "r", encoding="utf-8") as f:
    src = f.read()
orig = src

sm80_branch = '\n    } else if (!isSm120 && smCount == 108 && boardLen == 15 && totalB > 54 && (totalB % 54) == 0) {\n      microB = 54;\n      nChunks = totalB / 54;'
if sm80_branch in src:
    src = src.replace(sm80_branch, "", 1)

fp8_open = '__device__ __forceinline__ void mma_fp8_f16_16832(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {\n#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)\n  asm volatile('
fp8_orig = '__device__ __forceinline__ void mma_fp8_f16_16832(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {\n  asm volatile('
if fp8_open in src:
    idx = src.find(fp8_open)
    end_guard = src.find('\n#else\n  d[0] = d[1] = 0;\n#endif\n}', idx)
    if end_guard != -1:
        src = src[:idx] + fp8_orig + src[idx + len(fp8_open):end_guard] + '\n}' + src[end_guard + len('\n#else\n  d[0] = d[1] = 0;\n#endif\n}'):]

if src != orig:
    with open(p, "w", encoding="utf-8") as f:
        f.write(src)
    print("Normalized prior SM 8.0 inline edits in fastcuda_kernels.cu before patch check.")
PY
fi

# Apply SM120 FASTCUDA & streaming evalraw patches (fail closed on missing patch or conflict)
for pfile in \
  "$REPO_ROOT/patches/katagomo-sm120-fastcuda.patch" \
  "$REPO_ROOT/patches/katagomo-evalraw-streaming.patch"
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

# For SM 8.0 (A100), guard FP8 MMA PTX instruction and add 108-SM microB=54 heuristic
if [ "$GPU_ARCH" = "sm_80" ]; then
  python3 - <<'PY'
p = "cpp/neuralnet/fastcuda_kernels.cu"
with open(p, "r", encoding="utf-8") as f:
    src = f.read()

# 1. Guard mma_fp8_f16_16832 for SM < 89
old_fp8 = '__device__ __forceinline__ void mma_fp8_f16_16832(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {\n  asm volatile('
new_fp8 = '__device__ __forceinline__ void mma_fp8_f16_16832(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {\n#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)\n  asm volatile('
if '__CUDA_ARCH__ >= 890' not in src and old_fp8 in src:
    src = src.replace(old_fp8, new_fp8, 1)
    idx = src.find(new_fp8)
    end_asm = src.find(');\n}', idx)
    assert end_asm != -1
    src = src[:end_asm+2] + '\n#else\n  d[0] = d[1] = 0;\n#endif\n}' + src[end_asm+4:]

# 2. Add 108-SM A100 microB=54 wave-alignment branch
old_sm = '    } else if (isSm120 && smCount == 170 && boardLen == 15 && totalB > 85 && (totalB % 85) == 0) {\n      microB = 85;\n      nChunks = totalB / 85;'
new_sm = old_sm + '\n    } else if (!isSm120 && smCount == 108 && boardLen == 15 && totalB > 54 && (totalB % 54) == 0) {\n      microB = 54;\n      nChunks = totalB / 54;'
if 'smCount == 108' not in src and old_sm in src:
    src = src.replace(old_sm, new_sm, 1)

with open(p, "w", encoding="utf-8") as f:
    f.write(src)
print("Patched fastcuda_kernels.cu for A100 SM 8.0.")
PY
  COMPUTE_ARCH="compute_80"
else
  COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
fi

# Adjust CMake CUDA gencode target cleanly
python3 - <<PY
p = "cpp/CMakeLists.txt"
with open(p, "r", encoding="utf-8") as f:
    src = f.read()
import re
src = re.sub(
    r'-gencode=arch=compute_89,code=sm_89;-gencode=arch=compute_120a,code=sm_120a',
    f'-gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}',
    src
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
