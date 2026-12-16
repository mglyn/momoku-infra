# Mix9sVQ stage and label audit · 2026-12-16

Use the pinned trainer and local weights. Keep datasets, predictions, checkpoints
and credentials outside Git. In the commands below, run from the infra root.
On a scheduled GPU host run CUDA commands inside a reservation.

## v9.1 stage comparison

The stage probe uses the standard dense trainer at
`3aaf991663bd415fae10618588acf6eead7e35de`. Supply the two original configs
and final EMA files in `$RUN/{mix9s,mix9svq}/ckpts`. It accepts separate
machines for prediction and engine verification. Transfer the cache with the
unchanged oracle and export. The probe checks their hashes.

```bash
PYTHONPATH="$TRAINER" "$TRAINER/.venv/bin/python" eval/stage_probe.py \
  --run "$RUN" --oracle "$ORACLE" --weight "$WEIGHT" --cache "$CACHE"
python eval/stage_probe.py --oracle "$ORACLE" --weight "$WEIGHT" --cache "$CACHE" \
  --engine "$ENGINE" --output "$REPORT"
```

Score MSE uses P(win) + 0.5 P(draw) from the side to move. Trainer W/L/D
is reordered to match engine W/D/L. All stages mask occupied squares.
The first stage includes simulated integer operations. Bypass uses the
S2 weights without codebook lookup. Table substitutes the exported 10-bit
books and indices, retaining the trainer heads. Engine is Momoku AVX2
`1c1bb84`, with permille-rounded output. Only the middle two S2 variants
isolate immediate VQ changes. They cannot measure the effect VQ had on training.

| Stage | Oracle v2 MSE (1600) | Top 3 | STC positions MSE (694) | Top 3 |
|---|---:|---:|---:|---:|
| S1 EMA | .054035 | 74.63% | .051946 | 69.02% |
| S2 EMA bypass | .054673 | 74.88% | .051255 | 69.60% |
| S2 EMA VQ | .054584 | 74.38% | .051155 | 69.31% |
| S2 exported tables | .054580 | 74.38% | .051157 | 69.31% |
| Engine | .054584 | 74.38% | .051147 | 69.31% |

S2 VQ and the engine agree on the first move in all 2294 cases. Score MAE
is .000273 and .000279 respectively, maximum .005879 and .003597. The
694 positions include 84 selected swings, so use them for diagnosis only.
The export SHA-256 is `58f3a440b0017f0af9fd05a89bb5cddf2a43ca262d1bbe45f20810300495e550`.

## Matched reanalysis of blended training and validation samples

```bash
python eval/sample_blend.py "$ARCHIVE" "$SAMPLES" --count 16 --seed 20261216
python eval/build_oracle_bench.py --positions "$SAMPLES" --output "$REFS" \
  --katago "$KATAGO" --model "$B24" --visits 1600
python eval/oracle_audit.py "$REFS"
python eval/score_blend.py --samples "$SAMPLES" --oracle "$REFS" --engine "$ENGINE" \
  --weight official="$OFFICIAL" --weight v7="$V7" --weight v91="$WEIGHT" --output "$REPORT"
```

The archive preserves the order of shards in the original blended_v7 tar.
Within each of four groups draw 16 nonterminal positions at each ply
13–45, keeping D4-distinct boards among the sampled rows. This does not
check for duplication against the entire training corpus. Derive move
order by interleaving row-major stones. Packed boards omit actual history.
Require stone counts consistent with play from an empty board with no pass.
That restriction excludes 421997 of 4198172 MCTS training midgames, and
zero of 3069742 AB training midgames. Other opening rules can generate
different counts. No data was removed from training.

| Source (528 each) | TD4 target MSE | Official MSE | v7 MSE | v9.1 MSE |
|---|---:|---:|---:|---:|
| AB train | .00525 | .03894 | .03238 | .03208 |
| AB validation | .00460 | .04679 | .04842 | .04857 |
| MCTS train | .00856 | .04980 | .04722 | .04973 |
| MCTS validation | .00868 | .04571 | .04925 | .04869 |

The blended targets and the reference search share the b24 teacher.
This comparison measures consistency with that teacher. Validation
samples give the cleaner estimate of transfer. Source games can contribute
multiple positions, so the row standard errors are descriptive. No direct
Elo conclusions follow. Both networks' advantage on AB training positions
disappears on the AB validation sample. The next test targets generalization.

## Whole-corpus overlap audit

```bash
python eval/blend_overlap.py "$ARCHIVE" "$AUDIT" --oracle "$ORACLE" \
  --oracle "$DECISIONS" --exclusive-dir "$FRESH_DIR"
```

Compare both packed stone planes relative to the side to move, clearing
padding bits. Test all eight D4 transforms against all 12894124 training
rows. Count each evaluation row only once. Match rates were 3547/100000
for AB validation and 7920/82490 for MCTS validation. Of the external sets,
46/1600 Oracle v2 positions (45 openings and one midgame) and 3/694 STC
positions matched. After exclusions, engine score MSE was as follows.

| Set | Rows | Official | v7 | v9.1 |
|---|---:|---:|---:|---:|
| Oracle v2 | 1554 | .04953 | .05606 | .05596 |
| STC decisions | 691 | .04925 | .05200 | .05130 |
| Stratified AB validation | 518 | .04628 | .04813 | .04831 |
| Stratified MCTS validation | 474 | .04823 | .05260 | .05211 |

The training corpus and original validation files remain unchanged. Use
filtered reports alongside the original benchmark. Near neighbors and
different plies of the same game can still occur across splits.

## Orientation variance of exported scores

Run `python eval/symmetry_score.py --engine "$ENGINE" --oracle "$EXCLUSIVE" --bucket midgame_13_45 --weights official="$OFFICIAL" v7="$V7" v91="$WEIGHT" --output "$REPORT"`.
Omit the bucket option for the separate 691-position STC diagnostic set.
The engine reports W/D/L rounded to permille. The teacher target remains
fixed across all eight D4 transforms of each input. Uniformly averaging
the eight squared errors gives the squared error of the mean prediction
plus the population variance of the eight predictions.

| Set | Weight | Mean MSE across orientations | MSE of averaged score | RMS variation |
|---|---|---:|---:|---:|
| Oracle midgame (799) | Official | .070986 | .070895 | .00951 |
| | v7 | .082276 | .081960 | .01777 |
| | v9.1 | .080466 | .080152 | .01773 |
| STC (691) | Official | .048964 | .048876 | .00941 |
| | v7 | .051446 | .051212 | .01528 |
| | v9.1 | .051089 | .050856 | .01529 |

The excess orientation variance of v9.1 over Official accounts for 2.36%
of the uniformly oriented midgame MSE gap and 6.83% of the STC sample
gap. This only isolates the contribution to static score MSE for the current
weights. It cannot estimate effects on policy, training, search or Elo.

## Soft line reversal in S2

Use a fresh checkout of the dense trainer. Apply
`patches/trainer-vq-metrics.patch` and `patches/trainer-soft-reversal.patch`
with `git apply --ignore-whitespace`. Set `PYTHONPATH=$PWD:$TRAINER`.
Run `CUDA_VISIBLE_DEVICES=-1 "$TRAINER/.venv/bin/python" tests/verify_soft_reversal.py`.
Use the original v9.1 B1024 configs with fresh run directories and add
`loss_args.reversal_lambda: 0.25` in stage2.yaml. On the shared host the
first attempt failed the pipeline capacity check before training. Set
`data_pipeline.advanced.decoded_cache_bytes` to `9GiB` instead of `15GiB`
for the retry. This may affect throughput. Supply the identical S1
EMA to the split launcher in [REVERSAL_POOL.md](REVERSAL_POOL.md), without
the hard pooling patch. The S1 SHA-256 is
`6da29fa3b268c31f135e3fa8b2411381204159a0fad0e27dfeecc01c298708d5`.

For each mapping, compare distinct, non-palindromic line codes to their
reverse when both occur in the current batch. Sum squared differences
and divide by detached mean pair energy. Average the two mappings'
penalties before weighting. The penalty applies only during training.
The standard validation loss and engine layout remain unchanged.
Fix the budget at 56000 steps and evaluate the final EMA. Compare to v9.1
to attribute the change and v7 to assess promotion. Use real-clock STC
before any held-out LTC. Record each independently audited result.

### Final v9.2 diagnostics

The two runs processed 57,344,000 samples each in S2. With the same S1
initialization, v9.1 took 3,517 seconds and v9.2 took 4,407 seconds including
validation. Host cache size changed, so these times do not isolate penalty cost.
v9.2 export SHA-256 is `e8c5c39145a39e96f40300d7c672bfebe3cb1d768d095fc1b8fbbcc3474b6719`.

| Metric | v9.1 | v9.2 |
|---|---:|---:|
| Horizontal/vertical mapping reversal RMS (800 midgames) | 14.30% | 7.76% |
| Diagonal mapping reversal RMS (800 midgames) | 13.48% | 6.93% |
| Validation KL, value | .141930 | .142320 |
| Validation KL, policy | .708696 | .709109 |
| Validation VQ loss | .010077 | .006501 |
| Score MSE, filtered Oracle (1554) | .055962 | .055445 |
| Score MSE, filtered STC positions (691) | .051301 | .050826 |
| Mean MSE across orientations, Oracle midgame (799) | .080466 | .080444 |
| MSE of eight-way mean, Oracle midgame (799) | .080152 | .080270 |
| RMS score variation, Oracle midgame (799) | .01773 | .01319 |

The original orientation's MSE improved more than the uniform eight-orientation
average. The cluster-adjusted approximate 95% intervals for the single-orientation
score MSE change are [−.001177, +.000142] on Oracle and [−.001194, +.000245]
on STC positions. The orientation effect is measurable. The evidence for better
score predictions remains weak.
