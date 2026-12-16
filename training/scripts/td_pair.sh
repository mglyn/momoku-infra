#!/usr/bin/env bash
# Requires an isolated pinned trainer with trainer-td-pair.patch.
set -euo pipefail
: "${TRAINER_DIR:?set TRAINER_DIR}"
: "${PAIR:?set PAIR to a new directory outside the source tree}"
: "${DATA:?set DATA to the original blended_v7 directory}"
: "${SOURCE:?set SOURCE to the v7 export}"
root=$(cd "$(dirname "$0")"/../.. && pwd)
trainer=$(realpath "$TRAINER_DIR")
pair=$(realpath -m "$PAIR")
py="$trainer/.venv/bin/python"
export PYTHONPATH="$root:$trainer" OMP_NUM_THREADS=2
grep -q 'decode_target' "$trainer/dataset/raw_npz.py"
grep -q 'trace_batch' "$trainer/trainer/supervised.py"
mkdir "$pair"
for arm in control td25; do
    fraction=0
    if [[ "$arm" == td25 ]]; then fraction=0.25; fi
    export OUT="$pair/$arm"
    CUDA_VISIBLE_DEVICES=-1 "$py" "$root/training/scripts/fixed_mix9.py" prepare \
       --out "$OUT" --data "$DATA" --source "$SOURCE"
    printf '%s\n' "$fraction" > "$OUT/td_fraction"
    echo "Start $arm $(date -Is)"
    MOMOKU_TD_RUN="$OUT" MOMOKU_TD_FRACTION="$fraction" \
        bash "$root/training/scripts/train_fixed.sh" >"$OUT/train.log" 2>&1
    echo "Exported $arm $(date -Is)"
done
CUDA_VISIBLE_DEVICES=-1 "$py" - "$pair" <<'PY'
import json, sys
from pathlib import Path
from training.models.mix9.terminal import compare_runs
counts = compare_runs(sys.argv[1])
print("Differing batches", counts)
(Path(sys.argv[1]) / "comparison.json").write_text(json.dumps(counts, indent=2)+"\n")
PY
