# Mix9 data experiments

The [Rapfi paper, §4 and Appendix A.2](https://arxiv.org/pdf/2503.13178)
reports 30.8M KataGomo positions, 600k Adam updates at batch 128
(initial LR 0.001), and a ResNet-6b128f teacher trained on the same set.
The loss combines 75% teacher supervision and 25% original supervision.
The paper describes MixNet experiments. The released Mix9sVQ training
history is unknown. Position counts include possible duplicates.

## Terminal outcomes on MCTS rows, 2026-12-16

On sampled midgames scored by b24 with 1600 visits, interpolating 25%
TD0 into TD4 changed target score MSE as follows. The score is win plus
half draw, with all probabilities from the side to move.

| Source | Positions | TD4 | Interpolated |
|---|---:|---:|---:|
| Training MCTS | 528 | 0.008559 | 0.007131 |
| Validation MCTS | 474 | 0.009090 | 0.007473 |
| Training AB | 528 | 0.005251 | 0.008145 |
| Validation AB | 518 | 0.004563 | 0.007466 |

We selected only MCTS training shards for interpolation. On 132,230
of 8,173,307 MCTS rows the first WLD triple failed validation and the
original TD4 was retained. AB, validation and policy targets stayed
unchanged. This checks one label component on top of an existing blend.
It cannot reproduce the paper's full teacher or loss.

Use an isolated trainer checkout at 3aaf991663bd415fae10618588acf6eead7e35de
with its native extensions and environment. See [fixed heads](MIX9_FIXED.md)
for the source weight, engine and dependency requirements.

```bash
python -m eval.terminal_audit --archive "$ARCHIVE" --samples "$SAMPLES" \
  --oracle "$B24_REANALYSIS" --output "$AUDIT"
git -C "$TRAINER_DIR" apply --ignore-whitespace "$PWD/patches/trainer-td-pair.patch"
export TRAINER_DIR PAIR DATA SOURCE
gpu run -g 1 -t 30m -n td-pair -- bash training/scripts/td_pair.sh
for oracle in "$ORACLE_EXCLUSIVE" "$DECISIONS_EXCLUSIVE"; do
    python -m eval.paired_weights --engine "$ENGINE" --oracle "$oracle" \
      --base "$PAIR/control/value.bin.lz4" --candidate "$PAIR/td25/value.bin.lz4" \
      --output "$PAIR/$(basename "$oracle").delta.json"
done
```

Repacking the shards changes sampler order. Discard that comparison.
For the reported pair both arms read the same original files, apply the
treatment while decoding and hash the augmented tensors in order.
Both heads trained from the same frozen v7 features with seed 20261216,
4096 updates at batch 1024 and LR 0.0001. Every board and policy batch
matched. Every value batch differed. Policy-only exports had identical
SHA-256. Compare the value-only exports with the original v7 policy.

| External positions | Control MSE | TD25 MSE | Paired difference, approximate 95% interval |
|---|---:|---:|---:|
| 1554, 582 clusters | 0.056175 | 0.056304 | +0.000129 [−0.000130, +0.000387] |
| 691, 153 clusters | 0.051790 | 0.051795 | +0.000005 [−0.000325, +0.000335] |

Intervals account for shared games or openings within each set. They
omit training seed uncertainty. The label improvement did not translate
to a clear prediction gain in this short head-only test. No match queued.

- Value control SHA-256 `d22e30e702bc98c1c16d5095c79a019dbc73df1b266fc1f9b676c518627c5a25`
- Value TD25 SHA-256 `3878f3fb6901d4abfbb4d7f36f4dee52603129e384129e10ff16b36de9762bc6`
