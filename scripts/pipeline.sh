#!/usr/bin/env bash
set -euo pipefail

# Unified single-entry CLI for momoku-infra:
#   1) Setup unified Python 3.12 + torch==2.14.0+cu132 (vLLM-aligned) environment
#   2) Build FlashKataGomo (SM120), run selfplay datagen, and clean/audit .npz shards
#   3) Run GPU parity gate and two-stage Mix9s -> Mix9sVQ training -> .bin.lz4 export
#
# Run `bash scripts/pipeline.sh --help` for the full command map.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAINER_DIR="$REPO_ROOT/training/trainer"

resolve_python() {
  if [[ -n "${MOMOKU_TRAINER_PYTHON:-}" && -x "$MOMOKU_TRAINER_PYTHON" ]]; then
    echo "$MOMOKU_TRAINER_PYTHON"
  elif [[ -x "$TRAINER_DIR/.venv/bin/python" ]]; then
    echo "$TRAINER_DIR/.venv/bin/python"
  elif [[ -x "/opt/momoku-venv/bin/python" ]]; then
    echo "/opt/momoku-venv/bin/python"
  else
    command -v python3
  fi
}

usage() {
  cat <<'EOF'
momoku-infra unified pipeline (Env -> KataGomo Datagen -> Mix9s/Mix9sVQ Trainer)

Usage:
  bash scripts/pipeline.sh <command> [args...]

Stage 1 — Environment (Python 3.12 + torch==2.14.0+cu132 + triton 3.8.0, no pykeops)
  env [--recreate|--cpu]
      Install unified isolated venv & compile line_encoding_cpp.
      Optional overrides:
        VENV_DIR=/opt/momoku-venv                 (install onto root disk for reusable VM/container images)
        PYTORCH_INDEX_URL=<mirror>/whl/cu132      (optional PyTorch wheel mirror)
        PIP_INDEX_URL=<mirror>/simple             (optional PyPI mirror)
  doctor
      Print Python/PyTorch/CUDA/Triton/GPU/MemFree/extension health check.

Stage 2 — KataGomo & Alpha-Beta Datagen, Teacher Labeling, & Dataset Build
  katagomo-build [sm_120a]
      Clone pinned KataGomo, apply SM 12.0 FASTCUDA & streaming evalraw patches, and compile katago binary.
      Env: KATAGOMO_DIR (default: $PWD/KataGomo), CUDA_HOME (default: /usr/local/cuda).
  selfplay
      Launch FlashKataGomo MCTS selfplay validated against a frozen preset.
      Required env: KATAGO_BIN, MODELS_DIR, OUTPUT_DIR
      Optional env: SELFPLAY_PRESET (default: official_15m_baseline),
                    SELFPLAY_CFG (default: katagomo/configs/selfplay_f15_5090dv2_gold.cfg),
                    DURATION_SECONDS, MAX_GAMES_TOTAL, USE_CANHAZGPU=1, GPUS=1, TIMEOUT=355m.
  ab-datagen [args...]
      Run Momoku Alpha-Beta selfplay (datagen/momoku_ab_datagen.py) with frozen preset & provenance guards.
  label-stream [args...]
      Run streaming b24 teacher labeling (datagen/label_teacher_stream.py).
  build-dataset --config <cfg.yaml> [extra build_official_dataset.py args...]
      Build an audited dataset via datagen/build_official_dataset.py (no global hard D4 dedup,
      dynamic AB value lambda, 8-sym b24 KD, zero holdout leakage, reload-from-disk audit.json).
  audit-dataset --dir <dataset_dir> [extra args...]
      Run independent reload-from-disk cryptographic & invariant audit via build_official_dataset.py audit.
  sync-direct --src <audited_dir> --dest-host <user@host> --dest-port <port> --dest-dir <abs_dir> [args...]
      Fail-closed direct SSH dataset transfer (forbids ProxyJump/relays, verifies SHA-256 end-to-end).
  clean <raw_npz_dir> <clean_out_dir> [--source-stage raw_mcts|already_blended|kd_blended]
      Run D4 canonical dedup, draw cap, and policy quantization via clean_npz.py,
      then print dataset stats via audit_npz.py.
  unify --config <manifest.yaml|json> [extra unify_dataset.py args...]
      Run the two-pass unified dataset cleaning, harmonization, D4 dedup,
      holdout leakage exclusion, and audit pipeline via datagen/unify_dataset.py.

Stage 3 — Mix9s -> Mix9sVQ Training & Export (RTX 5090 / RTX 5090 D v2)
  parity <5090|5090dv2> [--preset <preset>] [extra verify-parity args...]
      Run zero-KeOps GPU numerical parity gate (Triton ops + 85k chunked VQ + S1 + S2)
      and write training/trainer/.mix9_parity_ok.json.
  train-preset <5090|5090dv2> <preset> <data_dir> <output_dir> [full|pilot] [extra train args...]
      Run frozen-preset training (e.g. official_15m_baseline) with mandatory parity gate &
      dataset audit.json SHA-256 verification, S1 -> S2 -> model.bin.lz4 export.
  train <5090|5090dv2> <data_dir> <output_dir> [full|pilot] [extra train args...]
      Run legacy/custom preflight, Stage 1 Mix9s, Stage 2 Mix9sVQ (chunked Triton VQ), and export
      <output_dir>/model.bin.lz4 (+ model.sha256).
      On shared canhazgpu hosts (e.g. 5090dv2), wrap with:
        gpu run -g 1 -n mix9-run -- bash scripts/pipeline.sh train-preset 5090dv2 official_15m_baseline <data> <out> full

Full guide: AGENTS.md
EOF
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

CMD="$1"
shift

case "$CMD" in
  -h|--help|help)
    usage
    ;;

  env)
    exec bash "$REPO_ROOT/scripts/setup_env.sh" "$@"
    ;;

  doctor)
    PY="$(resolve_python)"
    echo "=== momoku-infra doctor ==="
    echo "repo_root  : $REPO_ROOT"
    echo "python     : $PY"
    PYTHONPATH="$REPO_ROOT:$TRAINER_DIR" "$PY" - <<'PY'
import importlib, os, sys
from pathlib import Path

print(f"py_version : {sys.version.split()[0]}")
for mod in ("torch", "triton", "accelerate", "numpy", "yaml", "lz4", "line_encoding_cpp"):
    try:
        m = importlib.import_module(mod)
        ver = getattr(m, "__version__", "ok")
        print(f"  {mod:18s}: {ver}")
    except Exception as exc:
        print(f"  {mod:18s}: MISSING ({exc})")

import torch
print(f"cuda_avail : {torch.cuda.is_available()} (torch.version.cuda={torch.version.cuda})")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"gpu        : {p.name} ({p.total_memory / 1024**3:.1f} GiB, SM {p.major}.{p.minor})")

from training.models.mix9.preflight import read_linux_meminfo_gib
mi = read_linux_meminfo_gib()
if mi:
    print(f"linux_mem  : MemFree={mi.get('MemFree', 0):.1f} GiB, MemAvailable={mi.get('MemAvailable', 0):.1f} GiB, MemTotal={mi.get('MemTotal', 0):.1f} GiB")

stamp = Path(os.environ.get("TRAINER_DIR", "training/trainer")) / ".mix9_parity_ok.json"
print(f"parity_ok  : {'present' if stamp.is_file() else 'missing'} ({stamp})")
PY
    if command -v gpu >/dev/null 2>&1; then
      echo "canhazgpu  : available (use 'gpu run -g 1 -n <name> -- ...')"
    fi
    if [[ -n "${KATAGO_BIN:-}" ]]; then
      echo "katago_bin : $KATAGO_BIN ($( [[ -x "$KATAGO_BIN" ]] && echo ok || echo missing ))"
    fi
    ;;

  katagomo-build)
    GPU_ARCH="${1:-${GPU_ARCH:-sm_120a}}"
    export GPU_ARCH
    exec bash "$REPO_ROOT/katagomo/setup_katagomo.sh"
    ;;

  selfplay)
    export PRESET="${SELFPLAY_PRESET:-${PRESET:-official_15m_baseline}}"
    export SELFPLAY_PRESET="$PRESET"
    export SELFPLAY_CFG="${SELFPLAY_CFG:-$REPO_ROOT/katagomo/configs/selfplay_f15_5090dv2_gold.cfg}"
    if [[ "${USE_CANHAZGPU:-0}" == "1" ]]; then
      export GPUS="${GPUS:-1}"
      exec bash "$REPO_ROOT/katagomo/scripts/run_selfplay_canhazgpu.sh"
    else
      exec bash "$REPO_ROOT/katagomo/scripts/run_selfplay.sh"
    fi
    ;;

  ab-datagen)
    PY="$(resolve_python)"
    HAS_PRESET_OR_HELP=0
    for arg in "$@"; do
      if [[ "$arg" == "--preset" || "$arg" == --preset=* || "$arg" == "-h" || "$arg" == "--help" ]]; then
        HAS_PRESET_OR_HELP=1
        break
      fi
    done
    PRESET_ARGS=()
    if [[ "$HAS_PRESET_OR_HELP" == 0 ]]; then
      PRESET_ARGS=(--preset official_15m_baseline)
    fi
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/momoku_ab_datagen.py" "${PRESET_ARGS[@]}" "$@"
    ;;

  label-stream)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/label_teacher_stream.py" "$@"
    ;;

  build-dataset)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/build_official_dataset.py" build "$@"
    ;;

  audit-dataset)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/build_official_dataset.py" audit "$@"
    ;;

  sync-direct)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/scripts/sync_direct.py" "$@"
    ;;

  clean)
    if [[ $# -lt 2 ]]; then
      echo "Usage: bash scripts/pipeline.sh clean <raw_npz_dir> <clean_out_dir> [extra clean_npz.py args...]" >&2
      exit 2
    fi
    RAW_DIR="$1"
    OUT_DIR="$2"
    shift 2
    PY="$(resolve_python)"
    HAS_STAGE=0
    for arg in "$@"; do
      if [[ "$arg" == "--source-stage" || "$arg" == --source-stage=* ]]; then
        HAS_STAGE=1
      fi
    done
    STAGE_ARGS=()
    if [[ "$HAS_STAGE" == 0 ]]; then
      STAGE_ARGS=(--source-stage raw_mcts)
    fi
    "$PY" "$REPO_ROOT/katagomo/scripts/clean_npz.py" "$RAW_DIR" -o "$OUT_DIR" "${STAGE_ARGS[@]}" "$@"
    "$PY" "$REPO_ROOT/katagomo/scripts/audit_npz.py" "$OUT_DIR"
    ;;

  unify)
    PY="$(resolve_python)"
    exec "$PY" "$REPO_ROOT/datagen/unify_dataset.py" "$@"
    ;;

  parity)
    if [[ $# -lt 1 ]]; then
      echo "Usage: bash scripts/pipeline.sh parity <5090|5090dv2> [extra args...]" >&2
      exit 2
    fi
    PROFILE="$1"
    shift
    PY="$(resolve_python)"
    PYTHONPATH="$REPO_ROOT:$TRAINER_DIR" "$PY" -m training.models.mix9 verify-parity --profile "$PROFILE" "$@"
    ;;

  train-preset)
    if [[ $# -lt 4 ]]; then
      echo "Usage: bash scripts/pipeline.sh train-preset <5090|5090dv2> <preset> <data_dir> <output_dir> [full|pilot] [extra args...]" >&2
      exit 2
    fi
    PROFILE="$1"
    PRESET="$2"
    DATA_DIR="$3"
    OUT_DIR="$4"
    shift 4
    MODE="full"
    if [[ $# -ge 1 && ( "$1" == "full" || "$1" == "pilot" ) ]]; then
      MODE="$1"
      shift
    fi
    PY="$(resolve_python)"
    PYTHONPATH="$REPO_ROOT:$TRAINER_DIR" "$PY" -m training.models.mix9 train \
      --data "$DATA_DIR" \
      --output "$OUT_DIR" \
      --profile "$PROFILE" \
      --preset "$PRESET" \
      --mode "$MODE" \
      --require-parity \
      --require-dataset-audit \
      "$@"
    ;;

  train)
    if [[ $# -lt 3 ]]; then
      echo "Usage: bash scripts/pipeline.sh train <5090|5090dv2> <data_dir> <output_dir> [full|pilot] [extra args...]" >&2
      exit 2
    fi
    PROFILE="$1"
    DATA_DIR="$2"
    OUT_DIR="$3"
    shift 3
    MODE="full"
    if [[ $# -ge 1 && ( "$1" == "full" || "$1" == "pilot" ) ]]; then
      MODE="$1"
      shift
    fi
    PY="$(resolve_python)"
    PYTHONPATH="$REPO_ROOT:$TRAINER_DIR" "$PY" -m training.models.mix9 train \
      --data "$DATA_DIR" \
      --output "$OUT_DIR" \
      --profile "$PROFILE" \
      --mode "$MODE" \
      --require-parity \
      "$@"
    ;;

  *)
    echo "Unknown command: $CMD" >&2
    usage >&2
    exit 2
    ;;
esac
