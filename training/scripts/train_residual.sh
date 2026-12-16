#!/usr/bin/env bash
set -euo pipefail
: "${TRAINER_DIR:?set TRAINER_DIR}"
: "${PAIR:?set PAIR to output of prepare_residual.py}"
trainer=$(realpath "$TRAINER_DIR")
pair=$(realpath "$PAIR")
infra=$(cd "$(dirname "$0")"/../.. && pwd)
export PYTHONPATH="$infra:$trainer${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=6 PYTHONUNBUFFERED=1
export PATH="$trainer/.venv/bin:$PATH"
cd "$trainer"
grep -q 'score_residual_scale' trainer/loss/supervised.py
arms=(control residual)
if [[ "${OPENING_ONLY:-0}" == 1 ]]; then
    grep -q 'opening_policy' trainer/loss/supervised.py
    arms=(opening)
fi
for arm in "${arms[@]}"; do
    out="$pair/$arm"
    if test -f "$out/model.sha256"; then
        (cd "$out" && sha256sum -c model.sha256)
        continue
    fi
    echo "Starting $arm at $(date -Is)"
    "$trainer/.venv/bin/accelerate" launch --mixed_precision bf16 \
        --num_processes 1 --num_machines 1 --dynamo_backend inductor --dynamo_mode default \
        train.py -c "$out/stage2.yaml" >"$out/train.log" 2>&1
    if grep -Ei '(missing|unexpected) keys in state_dict' "$out/train.log"; then
        echo "Pretrained weight mismatch" >&2
        exit 1
    fi
    ema="$out/mix9svq/ckpts/$(cat "$out/ema-name")"
    test -s "$ema"
    "$trainer/.venv/bin/python" export.py -c "$out/mix9svq/run_config.yaml" -p "$ema" \
        -o "$out/model.bin.lz4" --export_type bin-lz4 \
        --export_args "{rules: [freestyle], boardsizes: [15]}" >"$out/export.log" 2>&1
    (cd "$out" && sha256sum model.bin.lz4 >model.sha256)
    echo "Exported $arm at $(date -Is)"
done
