#!/usr/bin/env bash
set -euo pipefail

# Unified environment installer for momoku-infra (RTX 5090 / RTX 5090 D v2).
# Pins PyTorch + CUDA to match vLLM main: Python 3.12 + torch==2.14.0+cu132 (triton 3.8.0).
#
# Usage:
#   bash scripts/setup_env.sh                 # CUDA cu132 unified venv in training/trainer/.venv
#   bash scripts/setup_env.sh --recreate      # Wipe & rebuild venv from scratch
#   bash scripts/setup_env.sh --cpu           # CPU-only venv (unit tests / CI)
#
# Optional env overrides:
#   PYTHON_BIN=/path/to/python3.12
#   VENV_DIR=/path/to/.venv                   (default: <repo>/training/trainer/.venv)
#   TORCH_VERSION=2.14.0
#   TORCH_CUDA_TAG=cu132
#   PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu132
#   PIP_INDEX_URL=<optional PyPI mirror>

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINER_DIR="$REPO_ROOT/training/trainer"
REQ_FILE="$REPO_ROOT/training/requirements-mix9.txt"

TORCH_VERSION="${TORCH_VERSION:-2.14.0}"
TORCH_CUDA_TAG="${TORCH_CUDA_TAG:-cu132}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/${TORCH_CUDA_TAG}}"
VENV_DIR="${VENV_DIR:-$TRAINER_DIR/.venv}"

CPU_ONLY=0
RECREATE=0
SKIP_SMOKE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) CPU_ONLY=1; shift ;;
    --recreate) RECREATE=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    -h|--help)
      sed -n '3,19p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

pick_python() {
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    echo "$PYTHON_BIN"
    return
  fi
  for cand in python3.12 "$HOME/miniconda3/bin/python3.12" "$HOME/miniconda3/bin/python" /opt/conda/bin/python3 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      local resolved
      resolved="$(command -v "$cand")"
      if "$resolved" -c 'import sys; raise SystemExit(0 if (3, 11) <= sys.version_info[:2] < (3, 15) else 1)' 2>/dev/null; then
        echo "$resolved"
        return
      fi
    fi
  done
  echo "ERROR: Could not find Python 3.11-3.14 (recommended: Python 3.12). Set PYTHON_BIN=/path/to/python3.12." >&2
  exit 1
}

PY_BASE="$(pick_python)"
PY_VER="$("$PY_BASE" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "[setup_env] Base Python: $PY_BASE ($PY_VER)"

if [[ "$CPU_ONLY" == 0 ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    echo "[setup_env] Host GPU:"
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || true
    DRIVER_CUDA="$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p' | head -n 1 || true)"
    if [[ -n "$DRIVER_CUDA" ]]; then
      echo "[setup_env] Driver max CUDA: $DRIVER_CUDA (target wheel: $TORCH_CUDA_TAG)"
    fi
  else
    echo "[setup_env] WARNING: nvidia-smi not found; installing CUDA wheel anyway (pass --cpu for CPU-only)." >&2
  fi
fi

if [[ "$RECREATE" == 1 && -d "$VENV_DIR" ]]; then
  echo "[setup_env] Removing existing venv: $VENV_DIR"
  rm -rf "$VENV_DIR"
fi

if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "[setup_env] Creating isolated venv (no system site-packages): $VENV_DIR"
  "$PY_BASE" -m venv "$VENV_DIR"
fi

PY="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"

# Use uv if available for much faster wheel installs, otherwise pip.
USE_UV=0
if command -v uv >/dev/null 2>&1; then
  USE_UV=1
fi

install_pkgs() {
  if [[ "$USE_UV" == 1 ]]; then
    uv pip install --python "$PY" "$@"
  else
    "$PIP" install --retries 5 --timeout 30 "$@"
  fi
}

echo "[setup_env] Upgrading pip/packaging tooling..."
if [[ "$USE_UV" == 0 ]]; then
  "$PY" -m pip install --retries 5 --timeout 30 --upgrade pip "setuptools>=78.1.1,<81.0.0" wheel
fi

if [[ "$CPU_ONLY" == 1 ]]; then
  echo "[setup_env] Installing CPU PyTorch ${TORCH_VERSION}..."
  install_pkgs "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu
else
  echo "[setup_env] Installing PyTorch ${TORCH_VERSION}+${TORCH_CUDA_TAG} from ${PYTORCH_INDEX_URL}..."
  install_pkgs "torch==${TORCH_VERSION}+${TORCH_CUDA_TAG}" --index-url "$PYTORCH_INDEX_URL"
  CTK_VER="$("$PY" -c 'import importlib.metadata as m; print(m.version("cuda-toolkit"))' 2>/dev/null || true)"
  if [[ -n "$CTK_VER" ]]; then
    echo "[setup_env] Installing cuda-toolkit[nvcc]==${CTK_VER} for SM80+ Flash-VQ..."
    NVCC_ARGS=("cuda-toolkit[nvcc]==${CTK_VER}")
    if [[ -n "${PIP_INDEX_URL:-}" ]]; then
      NVCC_ARGS+=(-i "$PIP_INDEX_URL")
    fi
    install_pkgs "${NVCC_ARGS[@]}"
  fi
fi

echo "[setup_env] Installing trainer & infra requirements from ${REQ_FILE}..."
PIP_REQ_ARGS=(-r "$REQ_FILE")
if [[ -n "${PIP_INDEX_URL:-}" ]]; then
  PIP_REQ_ARGS+=(-i "$PIP_INDEX_URL")
fi
install_pkgs "${PIP_REQ_ARGS[@]}"

echo "[setup_env] Building C++ extension line_encoding_cpp in ${TRAINER_DIR}..."
(
  cd "$TRAINER_DIR"
  "$PY" setup.py build_ext --inplace
)

# Emit a small sourceable helper for CUDA 13.2 / WSL2 runtime paths.
SITE_PKGS="$("$PY" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
CU13_HOME=""
CU13_LIB=""
if [[ -d "$SITE_PKGS/nvidia/cu13" ]]; then
  CU13_HOME="$SITE_PKGS/nvidia/cu13"
  if [[ -d "$CU13_HOME/lib" ]]; then
    CU13_LIB="$CU13_HOME/lib"
  fi
fi
WSL_LIB=""
if [[ -d /usr/lib/wsl/lib ]]; then
  WSL_LIB="/usr/lib/wsl/lib"
fi
EXTRA_LD="${WSL_LIB}${WSL_LIB:+${CU13_LIB:+:}}${CU13_LIB}"

cat > "$VENV_DIR/env.sh" <<EOF
# Auto-generated by scripts/setup_env.sh — source before manual commands.
export MOMOKU_INFRA_ROOT="$REPO_ROOT"
export TRAINER_DIR="$TRAINER_DIR"
export MOMOKU_TRAINER_PYTHON="$PY"
export PATH="$VENV_DIR/bin${CU13_HOME:+:$CU13_HOME/bin}:\$PATH"
export PYTHONPATH="$REPO_ROOT:$TRAINER_DIR\${PYTHONPATH:+:\$PYTHONPATH}"
export OMP_NUM_THREADS="\${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="\${OPENBLAS_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
${CU13_HOME:+export CUDA_HOME="$CU13_HOME"}
${CU13_HOME:+export CUDA_PATH="$CU13_HOME"}
${EXTRA_LD:+export LD_LIBRARY_PATH="$EXTRA_LD\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"}
${EXTRA_LD:+export LIBRARY_PATH="$EXTRA_LD\${LIBRARY_PATH:+:\$LIBRARY_PATH}"}
EOF

echo "[setup_env] Installed environment summary:"
"$PY" - <<'PY'
import sys, torch, accelerate, lz4, yaml
triton_ver = None
try:
    import triton
    triton_ver = triton.__version__
except Exception:
    pass
print(f"  python     : {sys.version.split()[0]} ({sys.executable})")
print(f"  torch      : {torch.__version__} (cuda={torch.version.cuda})")
print(f"  triton     : {triton_ver}")
print(f"  accelerate : {accelerate.__version__}")
print(f"  cuda_avail : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  gpu        : {p.name} ({p.total_memory / 1024**3:.1f} GiB, SM {p.major}.{p.minor})")
PY

if [[ "$SKIP_SMOKE" == 0 ]]; then
  echo "[setup_env] Running CPU LineTable smoke check..."
  CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$REPO_ROOT:$TRAINER_DIR" "$PY" "$REPO_ROOT/tests/verify_line_table.py"
fi

echo ""
echo "[setup_env] DONE."
echo "  Activate: source \"$VENV_DIR/env.sh\""
echo "  GPU parity gate: \"$PY\" -m training.models.mix9 verify-parity --profile <5090|5090dv2>"
