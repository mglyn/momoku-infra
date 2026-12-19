#!/usr/bin/env bash
set -euo pipefail

# End-to-end Stage 1 (Mix9s) -> Stage 2 (Mix9sVQ) -> .bin.lz4 export launcher.
# Maintained strictly for single-GPU RTX 5090 / RTX 5090 D v2 training.
# Runs fail-fast efficiency, hardware, and MemFree preflight before Stage 1.
#
# Usage:
#   TRAINER_DIR=/path/to/pytorch-nnue-trainer MOMOKU_GPU_PROFILE=5090 \
#   STAGE1_CFG=... STAGE2_CFG=... OUT_WEIGHT=... bash training/scripts/train_mix9svq.sh

: "${STAGE1_CFG:?Set STAGE1_CFG}"
: "${STAGE2_CFG:?Set STAGE2_CFG}"
# Split runs can export the verified S1 EMA and resume S2 on another host.
STAGE1_ONLY="${STAGE1_ONLY:-0}"
if [[ "$STAGE1_ONLY" == 1 && -n "${STAGE1_IMPORT:-}" ]]; then
  echo "STAGE1_ONLY and STAGE1_IMPORT are mutually exclusive" >&2
  exit 1
fi
: "${OUT_WEIGHT:?Set OUT_WEIGHT (output .bin.lz4 path)}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFRA_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
TRAINER_DIR="${TRAINER_DIR:-$INFRA_ROOT/training/trainer}"

# Resolve all caller-supplied paths to absolute paths BEFORE changing directories
STAGE1_CFG="$(realpath "$STAGE1_CFG")"
STAGE2_CFG="$(realpath "$STAGE2_CFG")"
OUT_WEIGHT="$(realpath -m "$OUT_WEIGHT")"
TRAINER_DIR="$(realpath "$TRAINER_DIR")"
if [[ -n "${STAGE1_IMPORT:-}" ]]; then
  STAGE1_IMPORT="$(realpath -e "$STAGE1_IMPORT")"
  : "${STAGE1_SHA256:?Set expected SHA256 of transferred S1 EMA}"
  printf '%s  %s\n' "$STAGE1_SHA256" "$STAGE1_IMPORT" | sha256sum --check --strict -
fi

NUM_PROCESSES="${NUM_PROCESSES:-1}"
DYNAMO_BACKEND="${DYNAMO_BACKEND:-inductor}"
STAGE1_DYNAMO_MODE="${STAGE1_DYNAMO_MODE:-reduce-overhead}"
STAGE2_DYNAMO_MODE="${STAGE2_DYNAMO_MODE:-reduce-overhead}"
MOMOKU_FUSE_LINES="${MOMOKU_FUSE_LINES:-1}"
MOMOKU_GRAPH_LINES="${MOMOKU_GRAPH_LINES:-1}"
MOMOKU_FLASH_VQ="${MOMOKU_FLASH_VQ:-1}"
MOMOKU_ALLOW_INEFFICIENT="${MOMOKU_ALLOW_INEFFICIENT:-0}"
MOMOKU_SKIP_HARDWARE_CHECK="${MOMOKU_SKIP_HARDWARE_CHECK:-0}"
MOMOKU_REQUIRE_PARITY="${MOMOKU_REQUIRE_PARITY:-0}"
MOMOKU_REQUIRE_DATASET_AUDIT="${MOMOKU_REQUIRE_DATASET_AUDIT:-0}"
RESUME_STAGE2="${RESUME_STAGE2:-0}"
ALLOW_NONFINAL_EMA="${ALLOW_NONFINAL_EMA:-0}"

export NUM_PROCESSES DYNAMO_BACKEND STAGE1_DYNAMO_MODE STAGE2_DYNAMO_MODE
export STAGE1_ONLY MOMOKU_FUSE_LINES MOMOKU_GRAPH_LINES MOMOKU_FLASH_VQ MOMOKU_ALLOW_INEFFICIENT
export MOMOKU_SKIP_HARDWARE_CHECK MOMOKU_REQUIRE_DATASET_AUDIT
export PYTHONPATH="${INFRA_ROOT}:${TRAINER_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

cd "$TRAINER_DIR"
if [[ -n "${MOMOKU_TRAINER_PYTHON:-}" ]]; then
  VENV_PY="$MOMOKU_TRAINER_PYTHON"
elif [[ -x "$TRAINER_DIR/.venv/bin/python" ]]; then
  VENV_PY="$TRAINER_DIR/.venv/bin/python"
else
  VENV_PY="$(command -v python3)"
fi
if [[ -n "${MOMOKU_TRAINER_ACCELERATE:-}" ]]; then
  VENV_ACC="$MOMOKU_TRAINER_ACCELERATE"
elif [[ -x "$TRAINER_DIR/.venv/bin/accelerate" ]]; then
  VENV_ACC="$TRAINER_DIR/.venv/bin/accelerate"
elif [[ -x "$(dirname "$VENV_PY")/accelerate" ]]; then
  VENV_ACC="$(dirname "$VENV_PY")/accelerate"
else
  VENV_ACC="$(command -v accelerate)"
fi

# Prefer venv's bundled nvidia/cu13 runtime (torch==2.14.0+cu132) over any older host /usr/local/cuda.
VENV_CU13="$("$VENV_PY" -c 'import os, sysconfig; p=os.path.join(sysconfig.get_path("purelib"), "nvidia", "cu13"); print(p if os.path.isdir(p) else "")' 2>/dev/null || true)"
if [[ -n "$VENV_CU13" ]]; then
  export CUDA_HOME="${CUDA_HOME:-$VENV_CU13}"
  export CUDA_PATH="$CUDA_HOME"
  EXTRA_LIB="$VENV_CU13/lib"
  if [[ -d /usr/lib/wsl/lib ]]; then
    EXTRA_LIB="/usr/lib/wsl/lib:$EXTRA_LIB"
  fi
  export LIBRARY_PATH="$EXTRA_LIB:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$EXTRA_LIB:${LD_LIBRARY_PATH:-}"
else
  CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
  export CUDA_HOME
  export CUDA_PATH="$CUDA_HOME"
  export LIBRARY_PATH="$CUDA_HOME/lib64:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
fi

# Mandatory fail-fast 5090 / 5090 D v2 efficiency, GPU, and MemFree preflight
PREFLIGHT_ARGS=(--stage1 "$STAGE1_CFG" --stage2 "$STAGE2_CFG" --check-shards)
if [[ "$STAGE1_ONLY" == 1 ]]; then
  PREFLIGHT_ARGS+=(--stage1-only)
fi
if [[ -n "${MOMOKU_GPU_PROFILE:-}" ]]; then
  PREFLIGHT_ARGS+=(--profile "$MOMOKU_GPU_PROFILE")
fi
if [[ "$MOMOKU_REQUIRE_PARITY" == 1 && -z "${MOMOKU_PARITY_STAMP:-}" ]]; then
  export MOMOKU_PARITY_STAMP="$TRAINER_DIR/.mix9_parity_ok.json"
fi
"$VENV_PY" -m training.models.mix9.preflight "${PREFLIGHT_ARGS[@]}"

find_stage_ema_ckpt() {
  local cfg_path="$1"
  local allow_nonfinal="$2"
  "$VENV_PY" - "$cfg_path" "$allow_nonfinal" <<'PY'
import contextlib, glob, json, os, re, sys, yaml

cfg_path = sys.argv[1]
allow_nonfinal = sys.argv[2] == "1"
with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

rundir = cfg["rundir"]
expected_iters = int(cfg["iterations"])
wsd_manifest = os.path.join(rundir, "wsd_stopped.json")
if os.path.isfile(wsd_manifest):
    with open(wsd_manifest, "r", encoding="utf-8") as mf:
        meta = json.load(mf)
    wsd_final = meta.get("final_iteration")
    if type(wsd_final) is not int or wsd_final <= 0 or wsd_final > expected_iters:
        raise SystemExit(
            f"ERROR: Invalid wsd_stopped.json final_iteration={wsd_final!r} "
            f"(configured iterations={expected_iters}) in {wsd_manifest}"
        )
    expected_iters = wsd_final
ema_decay = cfg.get("ema_decay")
if not ema_decay:
    raise SystemExit(f"ERROR: Config {cfg_path} does not set ema_decay")
with contextlib.redirect_stdout(sys.stderr):
    from model import build_model
    model = build_model(cfg["model_type"], **(cfg.get("model_args") or {}))
model_name = model.name

ckpt_dir = os.path.join(rundir, "ckpts")
exact_path = os.path.join(ckpt_dir, f"ckpt_ema{ema_decay}_{model_name}_{expected_iters:07d}.pt")
if os.path.isfile(exact_path):
    print(exact_path)
    raise SystemExit(0)

# Fallback scan strictly scoped to exact (ema_decay, model_name)
pattern = os.path.join(ckpt_dir, f"ckpt_ema{ema_decay}_{model_name}_*.pt")
cands = glob.glob(pattern)
if not cands:
    raise SystemExit(f"ERROR: No EMA checkpoint matching {pattern} (expected exact {exact_path})")

parsed = []
for p in cands:
    m = re.match(rf"^ckpt_ema{re.escape(str(ema_decay))}_{re.escape(model_name)}_(\d+)\.pt$", os.path.basename(p))
    if not m:
        continue
    parsed.append((int(m.group(1)), p))

if not parsed:
    raise SystemExit(f"ERROR: No valid EMA checkpoint filename matching model {model_name!r} in {ckpt_dir}")

parsed.sort(key=lambda t: t[0])
exact_matches = [p for it, p in parsed if it == expected_iters]
if exact_matches:
    print(exact_matches[-1])
    raise SystemExit(0)

latest_it, latest_p = parsed[-1]
if not allow_nonfinal:
    raise SystemExit(
        f"ERROR: Expected final EMA checkpoint at iteration {expected_iters} ({exact_path}), "
        f"but latest found for {model_name!r} is iteration {latest_it} ({latest_p}). "
        f"Set ALLOW_NONFINAL_EMA=1 only for intentional early-stopped runs."
    )
print(latest_p)
PY
}

check_stage2_clean_rundir() {
  local cfg_path="$1"
  local resume_flag="$2"
  "$VENV_PY" - "$cfg_path" "$resume_flag" <<'PY'
import os, sys, yaml
from model import build_model
from utils.file_utils import find_latest_ckpt

cfg_path = sys.argv[1]
resume_flag = sys.argv[2] == "1"
if resume_flag:
    raise SystemExit(0)

with open(cfg_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

rundir = cfg["rundir"]
ckpt_dir = os.path.join(rundir, "ckpts")
model = build_model(cfg["model_type"], **(cfg.get("model_args") or {}))
model_name = model.name

# Match Trainer._load_checkpoint() exact precedence:
#   1) rundir/ckpts/state_*.{pt,pth,sft,safetensors}
#   2) legacy rundir/state_* or rundir/ckpt_<model_name>*
hits = []
st_ckpts = find_latest_ckpt(ckpt_dir, "state_")
if st_ckpts:
    hits.append(st_ckpts)
st_root = find_latest_ckpt(rundir, "state_")
if st_root:
    hits.append(st_root)
legacy_root = find_latest_ckpt(rundir, f"ckpt_{model_name}")
if legacy_root:
    hits.append(legacy_root)

if hits:
    raise SystemExit(
        f"ERROR: Stage 2 rundir '{rundir}' already contains resumable checkpoint state "
        f"({hits}), which Trainer._load_checkpoint() loads BEFORE --load_from!\n"
        f"       Use a fresh rundir or set RESUME_STAGE2=1 explicitly."
    )
PY
}

# Pre-flight Stage 2 clean-rundir check BEFORE spending GPU time on Stage 1
if [[ "$STAGE1_ONLY" != 1 ]]; then
  check_stage2_clean_rundir "$STAGE2_CFG" "$RESUME_STAGE2"
fi

if [[ -n "${STAGE1_IMPORT:-}" ]]; then
  "$VENV_PY" - "$STAGE1_CFG" "$STAGE1_IMPORT" <<'PY'
import os, re, sys, yaml
from model import build_model
from utils.file_utils import load_torch_ckpt

with open(sys.argv[1], encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
model = build_model(cfg["model_type"], **cfg["model_args"])
bn = os.path.basename(sys.argv[2])
expected = f"ckpt_ema{cfg['ema_decay']}_{model.name}_{cfg['iterations']:07d}.pt"
if cfg.get("lr_scheduler_type") == "wsd":
    m = re.fullmatch(
        rf"ckpt_ema{re.escape(str(cfg['ema_decay']))}_{re.escape(model.name)}_(\d+)\.pt",
        bn,
    )
    if not m or not (1 <= int(m.group(1)) <= int(cfg["iterations"])):
        raise SystemExit(
            f"Expected WSD S1 EMA matching ckpt_ema{cfg['ema_decay']}_{model.name}_<iter>.pt "
            f"(1 <= iter <= {cfg['iterations']}), got {bn!r}"
        )
elif bn != expected:
    raise SystemExit(f"Expected final S1 EMA {expected}")
state, _, _ = load_torch_ckpt(sys.argv[2])
model.load_state_dict(state, strict=True)
PY
  STAGE1_CKPT="$STAGE1_IMPORT"
else
  echo "=== Stage 1: Mix9s (num_processes=${NUM_PROCESSES}, backend=${DYNAMO_BACKEND}/${STAGE1_DYNAMO_MODE}, fused=${MOMOKU_FUSE_LINES}, graph=${MOMOKU_GRAPH_LINES}) ==="
  "$VENV_ACC" launch --mixed_precision bf16 \
    --num_processes "$NUM_PROCESSES" --num_machines 1 \
    --dynamo_backend "$DYNAMO_BACKEND" --dynamo_mode "$STAGE1_DYNAMO_MODE" \
    train.py -c "$STAGE1_CFG"
  STAGE1_CKPT="$(find_stage_ema_ckpt "$STAGE1_CFG" "$ALLOW_NONFINAL_EMA")"
fi
echo "=== Stage 1 verified EMA checkpoint: $STAGE1_CKPT ==="
if [[ "$STAGE1_ONLY" == 1 ]]; then
  sha256sum "$STAGE1_CKPT"
  exit 0
fi

check_stage2_clean_rundir "$STAGE2_CFG" "$RESUME_STAGE2"

echo "=== Stage 2: Mix9sVQ (num_processes=${NUM_PROCESSES}, backend=${DYNAMO_BACKEND}/${STAGE2_DYNAMO_MODE}, fused=${MOMOKU_FUSE_LINES}, graph=${MOMOKU_GRAPH_LINES}, flash_vq=${MOMOKU_FLASH_VQ}) ==="
"$VENV_ACC" launch --mixed_precision bf16 \
  --num_processes "$NUM_PROCESSES" --num_machines 1 \
  --dynamo_backend "$DYNAMO_BACKEND" --dynamo_mode "$STAGE2_DYNAMO_MODE" \
  train.py -c "$STAGE2_CFG" --load_from "$STAGE1_CKPT"

RUNDIR2=$("$VENV_PY" -c "import yaml, sys; print(yaml.safe_load(open(sys.argv[1]))['rundir'])" "$STAGE2_CFG")
STAGE2_CKPT="$(find_stage_ema_ckpt "$STAGE2_CFG" "$ALLOW_NONFINAL_EMA")"
echo "=== Exporting $STAGE2_CKPT -> $OUT_WEIGHT ==="
"$VENV_PY" export.py \
  -c "$RUNDIR2/run_config.yaml" \
  -p "$STAGE2_CKPT" \
  -o "$OUT_WEIGHT" \
  --export_type bin-lz4 \
  --export_args "{rules: [freestyle], boardsizes: [15]}"

ls -lh "$OUT_WEIGHT"
