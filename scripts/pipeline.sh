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

Stage 2 — Datagen, Teacher Labeling, & Dataset Build (Independent Stages)
  katagomo-build [sm_120a]
      Clone pinned KataGomo, apply SM 12.0 FASTCUDA & streaming evalraw patches, and compile katago binary.
      Env: KATAGOMO_DIR (default: $PWD/KataGomo), CUDA_HOME (default: /usr/local/cuda).
  selfplay
      Launch FlashKataGomo MCTS selfplay (verified tight-draw gold defaults: 400v/100v, cheapSearchProb=0.75,
      maxMovesPerGame=110, earlyDrawThreshold=0.85, earlyDrawConsecTurns=4, earlyDrawProbSelfplay=0.92).
      Required env: KATAGO_BIN, MODELS_DIR, OUTPUT_DIR
      Optional env: SELFPLAY_CFG (default: katagomo/configs/selfplay_f15_5090dv2_gold.cfg),
                    STARTPOSES_DIR, DURATION_SECONDS, MAX_GAMES_TOTAL, USE_CANHAZGPU=1, GPUS=1, TIMEOUT=355m.
  ab-datagen [args...]
      Run Momoku Alpha-Beta selfplay (datagen/momoku_ab_datagen.py, verified defaults: 50k nodes, 150-ply).
      Can run on any CPU host; outputs compact .jsonl.gz shards (~5.5 MB per 1M rows).
  label-stream [args...]
      Run streaming 8-sym b24 teacher labeling on MCTS .npz OR AB .jsonl.gz shards
      via datagen/label_teacher_stream.py (~32k evals/s on 1x RTX 5090).
  relabel-ab [args...]
      Optional/legacy KataGomo MCTS analysis converter for AB .jsonl.gz -> .npz (datagen/relabel_ab_to_npz.py).
  build-dataset --config <cfg.yaml> [extra args...]
      Build an audited training dataset via datagen/build_dataset.py (no global hard D4 dedup,
      dynamic AB value lambda, 8-sym teacher KD, explicit MCTS/AB draw & ply shaping knobs,
      reload-from-disk audit.json, auto profile.json + dataset_report.html, optional --contract
      fail-closed gate, and --dry-run preview that skips writing/publishing to output_dir).
  audit-dataset --dir <dataset_dir> [extra args...]
      Re-run independent reload-from-disk cryptographic & invariant audit via datagen/build_dataset.py audit
      (pass --exclude-json / --exclude-jsonl to verify zero holdout leakage).
  profile-dataset --dir <dataset_dir> [extra args...]
      Compute fine-grained 12-ply-band distribution telemetry (profile.json + optional offline HTML report)
      covering W/L/D, |W-L| sharpness, dead-draw concentration, policy entropy/locality, opening geometry,
      and D4 natural duplication via datagen/dataset_profile.py profile.
  profile-diff <base> <cand> [--html <out.html>] [--json <out.json>]
      Compare two dataset profiles side-by-side with automatic distribution-drift alerts.
  profile-check --profile <profile.json|dir> --contract <contract.yaml> [extra args...]
      Enforce a versioned YAML distribution contract (fail-closed exit code 1 on error violations).
  profile-report <profile1> [profile2 ...] --out <report.html> [--contract <contract.yaml>]
      Render a standalone offline HTML comparison report across 1 or more dataset profiles.
  clean <raw_npz_dir> <clean_out_dir> [--source-stage raw_mcts|already_blended|kd_blended]
      Legacy single-directory NPZ cleaner (clean_npz.py + audit_npz.py).
  unify --config <manifest.yaml|json> [extra unify_dataset.py args...]
      Legacy D4-dedup dataset harmonizer (datagen/unify_dataset.py).

Stage 3 — Mix9s -> Mix9sVQ Training & Export (RTX 5090 / RTX 5090 D v2)
  parity <5090|5090dv2> [extra verify-parity args...]
      Run zero-KeOps GPU numerical parity gate (default S1 BS=2048, S2 BS=8192)
      and write training/trainer/.mix9_parity_ok.json.
  train <5090|5090dv2> <data_dir> <output_dir> [full|pilot] [extra train args...]
      Run preflight, Stage 1 Mix9s (default BS=2048, 400k, lr=0.001, step, ema=0.9999),
      Stage 2 Mix9sVQ (default BS=8192, 40k, lr=0.001, step, ema=0.9999, rot=false),
      and export <output_dir>/model.bin.lz4 (+ model.sha256).
      On shared canhazgpu hosts (e.g. 5090dv2), wrap with:
        gpu run -g 1 -n mix9-run -- bash scripts/pipeline.sh train 5090dv2 <data> <out> full

Stage 4 — Model Checkup (Track 1 Offline Oracle X-Ray + Track 2 White-Box AB Arena)
  checkup-model --weight <model.bin.lz4> --engine <momoku> --oracle <oracle.jsonl> --output <dir> [extra args...]
      Run Track 1 (weight anatomy + Oracle Value/Policy X-Ray) and optional Track 2
      (--with-arena --nodes 50000 order-preserving white-box AB arena) via eval/model_checkup.py.
  compare-models --ref <label=ref.bin.lz4> --candidates <c1> [c2 ...] --engine <momoku> --oracle <oracle.jsonl> --output <dir> [extra args...]
      Batch-compare a reference model against 1+ candidates and emit model_checkup_report.html.
  model-report <profile1.json> [profile2.json ...] --out <report.html> [--contract <contract.yaml>]
      Render an offline HTML comparison report from existing model_profile.json files.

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
    export SELFPLAY_CFG="${SELFPLAY_CFG:-$REPO_ROOT/katagomo/configs/selfplay_f15_5090dv2_gold.cfg}"
    export PYTHON_BIN="$(resolve_python)"
    if [[ "${USE_CANHAZGPU:-0}" == "1" ]]; then
      export GPUS="${GPUS:-1}"
      exec bash "$REPO_ROOT/katagomo/scripts/run_selfplay_canhazgpu.sh"
    else
      exec bash "$REPO_ROOT/katagomo/scripts/run_selfplay.sh"
    fi
    ;;

  ab-datagen)
    PY="$(resolve_python)"
    exec "$PY" "$REPO_ROOT/datagen/momoku_ab_datagen.py" "$@"
    ;;

  label-stream)
    PY="$(resolve_python)"
    exec "$PY" "$REPO_ROOT/datagen/label_teacher_stream.py" "$@"
    ;;

  relabel-ab)
    PY="$(resolve_python)"
    exec "$PY" "$REPO_ROOT/datagen/relabel_ab_to_npz.py" "$@"
    ;;

  build-dataset)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/build_dataset.py" build "$@"
    ;;

  audit-dataset)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/build_dataset.py" audit "$@"
    ;;

  profile-dataset)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/dataset_profile.py" profile "$@"
    ;;

  profile-diff)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/dataset_profile.py" diff "$@"
    ;;

  profile-check)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/dataset_profile.py" check "$@"
    ;;

  profile-report)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT:$REPO_ROOT/datagen:$REPO_ROOT/katagomo/scripts${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/datagen/dataset_profile.py" report "$@"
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

  checkup-model)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/eval/model_checkup.py" checkup "$@"
    ;;

  compare-models)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/eval/model_checkup.py" compare "$@"
    ;;

  model-report)
    PY="$(resolve_python)"
    exec env PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:${PYTHONPATH}}" \
      "$PY" "$REPO_ROOT/eval/model_checkup.py" report "$@"
    ;;

  *)
    echo "Unknown command: $CMD" >&2
    usage >&2
    exit 2
    ;;
esac
