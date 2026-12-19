#!/usr/bin/env bash
set -euo pipefail

# Clone pinned hzyhhzy/KataGomo, apply SM 12.0 FASTCUDA & optimization patches, and build.
# Target architecture: SM 12.0 (RTX 5090 / RTX 5090 D v2).
# Usage:
#   KATAGOMO_DIR=/path/to/KataGomo ./katagomo/setup_katagomo.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KATAGOMO_DIR="${KATAGOMO_DIR:-$PWD/KataGomo}"
KATAGOMO_COMMIT="4f4b7dadc4292330cd0cc0e3bf17ef0c889c3748"
GPU_ARCH="${GPU_ARCH:-sm_120a}"
BUILD_DIR="${BUILD_DIR:-$KATAGOMO_DIR/build_fastcuda_${GPU_ARCH}}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

# Fail-fast build dependency preflight (catches missing libzip-dev / zlib1g-dev / nvcc before compiling)
missing_deps=()
command -v cmake >/dev/null 2>&1 || missing_deps+=("cmake")
command -v g++ >/dev/null 2>&1 || missing_deps+=("g++")
NVCC_BIN=""
if [[ -x "$CUDA_HOME/bin/nvcc" ]]; then
  NVCC_BIN="$CUDA_HOME/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC_BIN="$(command -v nvcc)"
else
  missing_deps+=("nvcc (CUDA_HOME=$CUDA_HOME)")
fi
if ! ( (command -v pkg-config >/dev/null 2>&1 && pkg-config --exists libzip) || [[ -f /usr/include/zip.h ]] || [[ -f /usr/local/include/zip.h ]] ); then
  missing_deps+=("libzip-dev (zip.h)")
fi
if ! ( (command -v pkg-config >/dev/null 2>&1 && pkg-config --exists zlib) || [[ -f /usr/include/zlib.h ]] || [[ -f /usr/local/include/zlib.h ]] ); then
  missing_deps+=("zlib1g-dev (zlib.h)")
fi
if [[ ${#missing_deps[@]} -gt 0 ]]; then
  echo "ERROR: Missing required KataGomo build dependencies: ${missing_deps[*]}" >&2
  echo "Install on Ubuntu/Debian with: apt-get update && apt-get install -y cmake g++ libzip-dev zlib1g-dev" >&2
  exit 1
fi

if [ ! -d "$KATAGOMO_DIR/.git" ]; then
  git clone https://github.com/hzyhhzy/KataGomo.git "$KATAGOMO_DIR"
fi

cd "$KATAGOMO_DIR"
git fetch origin || true
git checkout "$KATAGOMO_COMMIT"

# Apply SM 12.0 FASTCUDA, MCTS NNEvaluator opt, streaming evalraw, U8 spatial H2D, & fused RMSNorm patches (fail closed on missing patch or conflict).
# Replay the patch stack in a scratch copy of touched files from $KATAGOMO_COMMIT so repeat runs and
# incremental upgrades remain idempotent even when later patches modify files created/edited by earlier ones.
COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
python3 - "$KATAGOMO_COMMIT" "$GPU_ARCH" "$COMPUTE_ARCH" \
  "$REPO_ROOT/patches/katagomo-sm120-fastcuda.patch" \
  "$REPO_ROOT/patches/katagomo-mcts-nneval-opt.patch" \
  "$REPO_ROOT/patches/katagomo-evalraw-streaming.patch" \
  "$REPO_ROOT/patches/katagomo-u8-spatial-h2d.patch" \
  "$REPO_ROOT/patches/katagomo-fused-rmsnorm-opt.patch" <<'PY'
import os, pathlib, re, subprocess, sys, tempfile

commit, gpu_arch, compute_arch, *patch_paths = sys.argv[1:]
for pp in patch_paths:
    if not os.path.isfile(pp):
        sys.exit(f"ERROR: Required patch file missing: {pp}")

gencode_re = re.compile(
    r"-gencode=arch=compute_[0-9a-zA-Z_]+,code=sm_[0-9a-zA-Z_]+"
    r"(?:;-gencode=arch=compute_[0-9a-zA-Z_]+,code=sm_[0-9a-zA-Z_]+)*"
)
gencode_target = f"-gencode=arch={compute_arch},code={gpu_arch}"

def normalize_file(rel: str, data: bytes | None) -> bytes | None:
    if data is None or rel != "cpp/CMakeLists.txt":
        return data
    txt = data.decode("utf-8", errors="surrogateescape")
    return gencode_re.sub(gencode_target, txt).encode("utf-8", errors="surrogateescape")

# Collect all file paths touched by any patch in the stack
touched: list[str] = []
seen: set[str] = set()
for pp in patch_paths:
    for ln in pathlib.Path(pp).read_text(encoding="utf-8", errors="surrogateescape").splitlines():
        m = re.match(r"^diff --git a/(.+?) b/(.+)$", ln)
        if m:
            rel = m.group(2)
            if rel not in seen:
                seen.add(rel)
                touched.append(rel)

def read_snapshot(root: pathlib.Path) -> dict[str, bytes | None]:
    snap: dict[str, bytes | None] = {}
    for rel in touched:
        fp = root / rel
        snap[rel] = normalize_file(rel, fp.read_bytes() if fp.is_file() else None)
    return snap

work_snap = read_snapshot(pathlib.Path("."))

with tempfile.TemporaryDirectory(prefix="katagomo_patch_verify_") as td:
    tmp = pathlib.Path(td)
    subprocess.run(["git", "-C", str(tmp), "init", "-q"], check=True)
    for rel in touched:
        res = subprocess.run(["git", "show", f"{commit}:{rel}"], capture_output=True)
        if res.returncode == 0:
            dst = tmp / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(res.stdout)

    # Record expected snapshot after prefix k = 0..len(patch_paths)
    prefix_snaps: list[dict[str, bytes | None]] = [read_snapshot(tmp)]
    for pp in patch_paths:
        r = subprocess.run(["git", "-C", str(tmp), "apply", pp], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"ERROR: Patch {os.path.basename(pp)} failed against pinned commit {commit}:\n{r.stderr}")
        prefix_snaps.append(read_snapshot(tmp))

matched_prefix = -1
for k in range(len(patch_paths), -1, -1):
    if work_snap == prefix_snaps[k]:
        matched_prefix = k
        break

if matched_prefix < 0:
    mismatched = [r for r in touched if work_snap[r] != prefix_snaps[-1][r]]
    sys.exit(
        f"ERROR: Working tree does not match pinned commit {commit} or any valid patch prefix "
        f"(mismatched files: {', '.join(mismatched)})"
    )

if matched_prefix == len(patch_paths):
    print(f"All {len(patch_paths)} KataGomo patches already applied.")
else:
    if matched_prefix > 0:
        print(f"First {matched_prefix}/{len(patch_paths)} KataGomo patches already applied; applying remaining...")
    for pp in patch_paths[matched_prefix:]:
        r = subprocess.run(["git", "apply", pp], capture_output=True, text=True)
        if r.returncode != 0:
            sys.exit(f"ERROR: Patch {os.path.basename(pp)} failed to apply:\n{r.stderr}")
        print(f"Applied {os.path.basename(pp)}")
PY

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

export PATH="$(dirname "$NVCC_BIN"):$CUDA_HOME/bin:$PATH"
cmake -S "$KATAGOMO_DIR/cpp" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_BACKEND=FASTCUDA \
  -DNO_GIT_REVISION=1 \
  -DCMAKE_CUDA_COMPILER="$NVCC_BIN"
cmake --build "$BUILD_DIR" -j "$(nproc)"
echo "Built KataGomo binary: $BUILD_DIR/katago"
