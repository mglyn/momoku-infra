#!/usr/bin/env bash
set -euo pipefail

# Generic FlashKataGomo selfplay launcher with fail-closed preset & provenance guardrails,
# optional wall-clock timeout, and graceful SIGINT flush.
# Required env vars (or pass via .env):
#   KATAGO_BIN, SELFPLAY_CFG, MODELS_DIR, OUTPUT_DIR
# Optional:
#   PRESET (default: official_15m_baseline; validates SELFPLAY_CFG against presets/<PRESET>.yaml
#           and stamps OUTPUT_DIR/run_manifest.json before launch; fails closed on any drift)
#   ALLOW_DIRTY (default: 0; set to 1 only for explicit local debugging on a dirty git tree)
#   DURATION_SECONDS (e.g., 36000 for 10h; sends SIGINT so KataGo flushes in-memory .npz buffers cleanly)
#   MAX_GAMES_TOTAL (default: 5000000)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${KATAGO_BIN:?Set KATAGO_BIN to compiled katago binary}"
: "${SELFPLAY_CFG:?Set SELFPLAY_CFG to selfplay .cfg file}"
: "${MODELS_DIR:?Set MODELS_DIR to directory containing .bin.gz model}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to output data directory}"

PRESET="${PRESET:-official_15m_baseline}"
ALLOW_DIRTY="${ALLOW_DIRTY:-0}"
MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-5000000}"
DURATION_SECONDS="${DURATION_SECONDS:-0}"
LOG_FILE="${LOG_FILE:-$OUTPUT_DIR/selfplay.log}"

if [[ -n "${MOMOKU_TRAINER_PYTHON:-}" && -x "$MOMOKU_TRAINER_PYTHON" ]]; then
  PY="$MOMOKU_TRAINER_PYTHON"
elif [[ -x "$REPO_ROOT/training/trainer/.venv/bin/python" ]]; then
  PY="$REPO_ROOT/training/trainer/.venv/bin/python"
elif [[ -x "/opt/momoku-venv/bin/python" ]]; then
  PY="/opt/momoku-venv/bin/python"
else
  PY="$(command -v python3)"
fi

mkdir -p "$OUTPUT_DIR"

PROV_ARGS=(
  "$REPO_ROOT/datagen/provenance.py" verify-selfplay
  --preset "$PRESET"
  --config "$SELFPLAY_CFG"
  --katago-bin "$KATAGO_BIN"
  --models-dir "$MODELS_DIR"
  --output-dir "$OUTPUT_DIR"
  --max-games-total "$MAX_GAMES_TOTAL"
  --duration-seconds "$DURATION_SECONDS"
  --repo-root "$REPO_ROOT"
)
if [[ "$ALLOW_DIRTY" == "1" ]]; then
  PROV_ARGS+=(--allow-dirty)
fi

"$PY" "${PROV_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"

echo "[$(date '+%F %T')] Starting selfplay: preset=$PRESET bin=$KATAGO_BIN cfg=$SELFPLAY_CFG out=$OUTPUT_DIR duration=${DURATION_SECONDS}s" | tee -a "$LOG_FILE"

if [ "$DURATION_SECONDS" -gt 0 ]; then
  timeout --signal=SIGINT --kill-after=120s "${DURATION_SECONDS}s" \
    "$KATAGO_BIN" selfplay \
      -models-dir "$MODELS_DIR" \
      -output-dir "$OUTPUT_DIR" \
      -config "$SELFPLAY_CFG" \
      -max-games-total "$MAX_GAMES_TOTAL" \
      2>&1 | tee -a "$LOG_FILE" || true
else
  exec "$KATAGO_BIN" selfplay \
    -models-dir "$MODELS_DIR" \
    -output-dir "$OUTPUT_DIR" \
    -config "$SELFPLAY_CFG" \
    -max-games-total "$MAX_GAMES_TOTAL" \
    2>&1 | tee -a "$LOG_FILE"
fi

echo "[$(date '+%F %T')] Selfplay exited cleanly." | tee -a "$LOG_FILE"
