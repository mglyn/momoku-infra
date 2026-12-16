# Mix9sVQ head experiments from exported weights

This path starts from an existing 64f32p64v32d 15×15 Freestyle export.
Use it for fast comparisons of value and policy training objectives. It loads
both 10-bit codebooks and both line index tables, and keeps them and the
DWConv parameters fixed. The full tower, VQ search and codebook updates are
absent. Head weights start from the actual quantized values in the file.
The original pre-quantization weights and optimizer state cannot be recovered.

## Run

Use a clean pinned trainer as described in the [Mix9 setup](../training/models/mix9/README.md).
The fixed model registers separately and uses the standard trainer's input
pipeline and heads. Set V7 to a local file, BLENDED_V7 to the directory of
training and validation shards, and OUT to a new directory outside Git.
Keep the source file available at the same path for export and resume.
Use NumPy and Python lz4 for binary checks.

```bash
export PYTHONPATH="$PWD:$TRAINER"
PY="$TRAINER/.venv/bin/python"
CUDA_VISIBLE_DEVICES=-1 "$PY" tests/verify_fixed.py --weight "$V7" \
    --oracle "$ORACLE" --output "$PREDICTIONS"
CUDA_VISIBLE_DEVICES=-1 "$PY" training/scripts/fixed_mix9.py prepare \
    --out "$OUT" --data "$BLENDED_V7" --source "$V7" --steps 4096 --heads both
gpu run -g 1 -t 30m -n v7-fixed-heads -- env TRAINER_DIR="$TRAINER" OUT="$OUT" \
    bash training/scripts/train_fixed.sh
(cd "$OUT" && sha256sum -c weights.sha256)
python -m eval.head_check --engine "$ENGINE" --base "$V7" --run "$OUT" \
    --oracle "$ORACLE_EXCLUSIVE" --output "$OUT/filtered.json"
```

The GPU reservation above is for whj. The CPU diagnostic takes no training
targets from the oracle. It checks the untouched decompressed payload byte
for byte, then performs a synthetic value step in a temporary directory.
Training uses the standard v7 data and B1024 settings, with 9 GiB decoded
cache, seed 20261216, initial AdamW LR .0001, cosine decay and EMA .998.

With `--heads both`, one training run produces three outputs. They differ in
which tensors are copied from the final EMA into the original binary. This
isolates head effects at inference. It does not establish that separate
optimization would yield identical models, since global gradient clipping
can couple both heads. For separate training choose `--heads value` or
`--heads policy` and use `eval/nnue_bench.py` for the single export.
Exports refuse to overwrite existing files.

## 2026-12-16 pilot

Source v7 SHA-256 `355755449268ff10d1002d45aa16cd44878b30541474c18b74b5cfd2c06cb9b6`.
Before training, the PyTorch reconstruction agreed with Momoku AVX2
`1c1bb84` on 1600/1600 first choices. Maximum W/D/L difference was .000982
and maximum top-choice probability difference was .000500, consistent
with the engine's permille reporting. After training, across both filtered
sets (2245 positions) the engine returned the same cp and W/D/L after
replacing only the policy head. Replacing only the value head preserved
every reported policy entry. The combined export reproduced the corresponding
single-head outputs exactly.

| Metric | v7 | Updated head |
|---|---:|---:|
| Filtered Oracle score MSE | .056059 | .056175 |
| Filtered Oracle Top-3 | 74.84% | 74.77% |
| STC sampled score MSE | .052000 | .051790 |
| STC sampled Top-3 | 69.03% | 69.32% |

The 5090 D v2 run took 168.91 seconds for training and 31.40 seconds for
validation. The median of the 15 windows after the first 256 steps was
34.63 steps/s. This excludes setup and export. The training budget changed
8,713 of 106,688 value FC weights and 2,430 of 37,888 policy FC weights
after quantization. The pilot validates the training path. It has no Elo claim.
