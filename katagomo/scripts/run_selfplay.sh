#!/usr/bin/env bash
set -euo pipefail

# Generic FlashKataGomo selfplay launcher with optional wall-clock timeout and graceful SIGINT flush.
# Required env vars (or pass via .env):
#   KATAGO_BIN, SELFPLAY_CFG, MODELS_DIR, OUTPUT_DIR
# Optional:
#   DURATION_SECONDS (e.g., 36000 for 10h; sends SIGINT so KataGo flushes in-memory .npz buffers cleanly)
#   MAX_GAMES_TOTAL (default: 5000000)

: "${KATAGO_BIN:?Set KATAGO_BIN to compiled katago binary}"
: "${SELFPLAY_CFG:?Set SELFPLAY_CFG to selfplay .cfg file}"
: "${MODELS_DIR:?Set MODELS_DIR to directory containing .bin.gz model}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to output data directory}"

MAX_GAMES_TOTAL="${MAX_GAMES_TOTAL:-5000000}"
DURATION_SECONDS="${DURATION_SECONDS:-0}"
LOG_FILE="${LOG_FILE:-$OUTPUT_DIR/selfplay.log}"

mkdir -p "$OUTPUT_DIR"

echo "[$(date '+%F %T')] Starting selfplay: bin=$KATAGO_BIN cfg=$SELFPLAY_CFG out=$OUTPUT_DIR duration=${DURATION_SECONDS}s" | tee -a "$LOG_FILE"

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
