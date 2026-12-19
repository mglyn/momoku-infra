#!/usr/bin/env bash
set -euo pipefail

# FlashKataGomo MCTS selfplay launcher (works on dedicated GPUs and canhazgpu clusters).
#
# Required env vars:
#   KATAGO_BIN    Path to compiled katago binary
#   SELFPLAY_CFG  Path to selfplay .cfg file
#   MODELS_DIR    Directory containing the teacher .bin.gz model
#   OUTPUT_DIR    Output directory for tdata/vdata .npz shards
#
# Optional env vars:
#   STARTPOSES_DIR    Override `startPosesFromSgfDir` cleanly via a runtime copy of SELFPLAY_CFG
#   DURATION_SECONDS  Wall-clock limit (default: 0 = unlimited; sends SIGINT for clean flush)
#   MAX_GAMES_TOTAL   Maximum games per run (default: 5000000)

: "${KATAGO_BIN:?Set KATAGO_BIN to compiled katago binary}"
: "${SELFPLAY_CFG:?Set SELFPLAY_CFG to selfplay .cfg file}"
: "${MODELS_DIR:?Set MODELS_DIR to directory containing .bin.gz model}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to output data directory}"

if [[ ! -x "$KATAGO_BIN" ]]; then
  echo "ERROR: KATAGO_BIN is not executable: $KATAGO_BIN" >&2
  exit 2
fi
if [[ ! -f "$SELFPLAY_CFG" ]]; then
  echo "ERROR: SELFPLAY_CFG not found: $SELFPLAY_CFG" >&2
  exit 2
fi
if [[ ! -d "$MODELS_DIR" ]]; then
  echo "ERROR: MODELS_DIR not found: $MODELS_DIR" >&2
  exit 2
fi

MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-5000000}"
DURATION_SECONDS="${DURATION_SECONDS:-0}"
LOG_FILE="${LOG_FILE:-$OUTPUT_DIR/selfplay.log}"

mkdir -p "$OUTPUT_DIR"

EFFECTIVE_CFG="$OUTPUT_DIR/effective_selfplay.cfg"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
if [[ -n "${PYTHON_BIN:-}" && -x "$PYTHON_BIN" ]]; then
  PY_CMD="$PYTHON_BIN"
elif [[ -x "$REPO_ROOT/training/trainer/.venv/bin/python" ]]; then
  PY_CMD="$REPO_ROOT/training/trainer/.venv/bin/python"
elif [[ -x "/opt/momoku-venv/bin/python" ]]; then
  PY_CMD="/opt/momoku-venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY_CMD="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY_CMD="$(command -v python)"
else
  echo "ERROR: No Python interpreter found (set PYTHON_BIN or install training/trainer/.venv)." >&2
  exit 2
fi

"$PY_CMD" - "$SELFPLAY_CFG" "$EFFECTIVE_CFG" "${STARTPOSES_DIR:-}" <<'PY'
import os, re, sys
from pathlib import Path

src_cfg, dst_cfg, override_sp = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].strip()
lines = src_cfg.read_text(encoding="utf-8").splitlines()
out_lines = []
found_sp = False
sp_prob = 0.0
sp_dir = ""

for line in lines:
    stripped = line.split("#", 1)[0].strip()
    if "=" in stripped:
        k, v = [p.strip() for p in stripped.split("=", 1)]
        if k == "startPosesProb":
            try:
                sp_prob = float(v)
            except ValueError:
                pass
        elif k == "startPosesFromSgfDir":
            found_sp = True
            if override_sp:
                line = f"startPosesFromSgfDir = {override_sp}"
                sp_dir = override_sp
            else:
                sp_dir = v
    out_lines.append(line)

if override_sp and not found_sp:
    out_lines.append(f"startPosesFromSgfDir = {override_sp}")
    sp_dir = override_sp

if sp_prob > 0.0:
    if not sp_dir or not os.path.isdir(sp_dir):
        raise SystemExit(
            f"ERROR: startPosesProb={sp_prob} requires an existing SGF directory, got {sp_dir!r}. "
            "Set STARTPOSES_DIR=/path/to/sgf_dir or update startPosesFromSgfDir."
        )
    has_sgf = any(
        fn.endswith(".sgf")
        for _, _, fns in os.walk(sp_dir)
        for fn in fns
    )
    if not has_sgf:
        raise SystemExit(f"ERROR: startPosesFromSgfDir contains no .sgf files: {sp_dir}")

dst_cfg.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
PY

echo "[$(date '+%F %T')] Starting selfplay: bin=$KATAGO_BIN cfg=$EFFECTIVE_CFG out=$OUTPUT_DIR duration=${DURATION_SECONDS}s" | tee -a "$LOG_FILE"

if [ "$DURATION_SECONDS" -gt 0 ]; then
  set +e
  timeout --signal=SIGINT --kill-after=120s "${DURATION_SECONDS}s" \
    "$KATAGO_BIN" selfplay \
      -models-dir "$MODELS_DIR" \
      -output-dir "$OUTPUT_DIR" \
      -config "$EFFECTIVE_CFG" \
      -max-games-total "$MAX_GAMES_TOTAL" \
      2>&1 | tee -a "$LOG_FILE"
  RC="${PIPESTATUS[0]}"
  set -e
  if [[ "$RC" -ne 0 && "$RC" -ne 124 ]]; then
    echo "ERROR: KataGomo selfplay exited unexpectedly with status $RC" >&2
    exit "$RC"
  fi
else
  exec "$KATAGO_BIN" selfplay \
    -models-dir "$MODELS_DIR" \
    -output-dir "$OUTPUT_DIR" \
    -config "$EFFECTIVE_CFG" \
    -max-games-total "$MAX_GAMES_TOTAL" \
    2>&1 | tee -a "$LOG_FILE"
fi

echo "[$(date '+%F %T')] Selfplay exited cleanly." | tee -a "$LOG_FILE"
