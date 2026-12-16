# Reversal pooling for Mix9sVQ

Can a shared directional encoder keep the useful differences between the two
orientations of a line while producing an orientation-invariant lookup table?

In each of the two mappings let a and b be the 64-channel outputs for the
forward and reversed line, aligned at the same square. The new output is
`(a + b + W abs(a - b)) / 2`. W is a learned 64×64 matrix initialized to zero.
Swapping a and b leaves the result invariant. All five directional convolution
layers keep their independent left and right taps. The lookup table is generated
by the same mapping used for training. The engine ABI and lookup count stay
unchanged. DWConv and the quadrant weights retain their original parameters,
so this does not impose full D4 invariance on the whole network.

## Reproduction

Start with two fresh copies of trainer commit
`3aaf991663bd415fae10618588acf6eead7e35de` with its Python dependencies,
KeOps and C++ extensions installed. The shared VQ metric patch reproduces the
one-time codebook initialization transition used for B1024 on the training host.
Do not stack these changes on the older hard-D4 patch.

```bash
for trainer in "$CONTROL" "$CANDIDATE"; do
  git -C "$trainer" apply --ignore-whitespace "$PWD/patches/trainer-vq-metrics.patch"
done
git -C "$CANDIDATE" apply --ignore-whitespace "$PWD/patches/trainer-reversal-pool.patch"
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$CANDIDATE" "$CANDIDATE/.venv/bin/python" tests/verify_reversal_pool.py
python training/scripts/b1024.py --data "$BLENDED_V7" --output "$RUN" --reversal-pool --pilot
gpu run -g 1 -n reversal-pilot -- env TRAINER_DIR="$CANDIDATE" \
  STAGE1_CFG="$RUN/stage1.yaml" STAGE2_CFG="$RUN/stage2.yaml" \
  OUT_WEIGHT="$RUN/model.bin.lz4" STAGE1_DYNAMO_MODE=default \
  bash training/scripts/train_mix9svq.sh
```

Use fresh directories for pilot and full runs. Remove `--pilot` for the full
192k + 56k budget. Omit `--reversal-pool` and use the control trainer for B1024.
Only the mapping changes between these two runs. A pilot validates mechanics,
including export and engine load. Its Elo would not estimate full-budget strength.

## Measurements

Use the same frozen Oracle v2 positions for each probe. The Python probe uses
NumPy and python-lz4. For checkpoint diagnostics set PYTHONPATH to the
corresponding trainer. Compare both stages and the engine-consumed codebooks.

```bash
PYTHONPATH="$CANDIDATE" "$CANDIDATE/.venv/bin/python" tests/verify_line_encoding.py "$ORACLE"
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$CANDIDATE" "$CANDIDATE/.venv/bin/python" \
  eval/checkpoint_probe.py --config "$RUN/stage1.yaml" --oracle "$ORACLE"
python eval/mapping_probe.py --oracle "$ORACLE" --weights "$OFFICIAL" "$V7" "$RUN/model.bin.lz4"
```

Relative RMS is the square root of summed squared feature differences divided
by summed mean squared norms of the two orientations. Each of the 800 midgame
positions contributes 450 orthogonal and 450 diagonal codes, including boundaries
and occupied squares. The 15×15 trainer extension agreed on all 720,000 codes
and all 115,200 codes on 128 seeded random boards.

| Weight | Orthogonal error | Diagonal error |
| --- | ---: | ---: |
| Official Mix9sVQ | 1.36% | 2.22% |
| v7 | 19.63% | 16.91% |
| v9 EMA | 18.36% | 17.21% |
| v7_all_sym | 0% | 0% |

Mapping error is diagnostic. Evaluate Elo separately under the real-clock
STC and held-out LTC protocol. Use the same search options for both networks.

## Throughput check on 2026-12-16

Standard Mix9s S1, BF16, batch 1024, Inductor default, median of seven
64-step windows after the first 64 warm-up steps. The 5090 D v2 ran at
26.27 steps/s and the RTX PRO 6000 Blackwell Server Edition at 26.89
steps/s (+2.36%). On the PRO, reversal pooling ran at 12.74 steps/s.
This measures the available environments. The 5090 used PyTorch 2.14
and the full dataset. The PRO used PyTorch 2.7, two cached training
shards and a smaller shuffle window. Its Triton VQ kernel failed during
compilation. Disabling accelerated search passed the pilot and exported
a model loadable by Momoku. S2 timings across these stacks are confounded.

For a split run set `STAGE1_ONLY=1` on the first host. Back up its verified
EMA checkpoint with its original filename. Supply the original checksum in
`STAGE1_SHA256` and a local path in `STAGE1_IMPORT` on the second host, with
matching model configs, identical data and a fresh S2 output directory.
