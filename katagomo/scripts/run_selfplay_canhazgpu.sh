#!/usr/bin/env bash
set -euo pipefail

# Wrapper for shared clusters managed by canhazgpu (`gpu run`).
# Example:
#   GPUS=2 TIMEOUT=357m KATAGO_BIN=... SELFPLAY_CFG=... MODELS_DIR=... OUTPUT_DIR=... ./run_selfplay_canhazgpu.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPUS="${GPUS:-1}"
TIMEOUT="${TIMEOUT:-355m}"

exec gpu run --gpus "$GPUS" --timeout "$TIMEOUT" -- bash "$SCRIPT_DIR/run_selfplay.sh"
