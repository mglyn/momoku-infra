#!/usr/bin/env bash
set -euo pipefail
: "${TRAINER_DIR:?set TRAINER_DIR}"
: "${OUT:?set OUT to a fresh run directory}"
root=$(cd "$(dirname "$0")"/../.. && pwd)
out=$(realpath -m "$OUT")
trainer=$(realpath "$TRAINER_DIR")
export PYTHONPATH="$root:$trainer${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 TORCHINDUCTOR_COMPILE_THREADS=6
py="$trainer/.venv/bin/python"
script="$root/training/scripts/fixed_mix9.py"
cd "$trainer"
"$trainer/.venv/bin/accelerate" launch --mixed_precision bf16 \
    --num_processes 1 --num_machines 1 --dynamo_backend inductor --dynamo_mode default \
    "$script" train --out "$out"
"$py" "$script" export --out "$out"
(cd "$out" && sha256sum -c weights.sha256)
