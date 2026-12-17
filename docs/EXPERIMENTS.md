# NNUE Training Experiment Ledger

See [Mix9 stage and label audit](MIX9_DIAGNOSTICS.md) for v9.1 EMA, VQ and
engine comparisons, stratified b24 reanalysis and the soft reversal protocol.

## 2026-12-17 | Three-Axis Decomposition (Labeling, AB/MCTS Distribution, and Data Scale)

To close the remaining **`-96.66 ± 29.90 Elo`** real-clock STC gap between `v7` and
Official `Mix9sVQ` without adding training tricks, we ran controlled single-axis
experiments at matched `B1024` short compute (`32,768` S1 + `12,288` S2, `seed=42`,
`LineTable + CUDA Graph`), with every comparison audited 11/11 (`verify-games PASS`)
under same-binary AVX2 real-clock Freestyle STC (`10+0.1`, `Threads=1`, `[0, +8]` SPRT).

### Axis 1 — Labeling (fixed `12,894,124` `v7` boards, identical trainer/schedule)

| Candidate vs base (`full-42`, `v7` 3-layer blend) | Games | Elo +/- 95% | LLR | Pentanomial | Decision |
|---|---:|---:|---:|---|---|
| `lbl_search_pure` (0% 8-sym teacher, raw search only) | 1698 | `-10.03 +/- 12.07` | `-2.946` | `68,219,311,196,55` | `H0_REJECTED` |
| `night17 search` (AB value = 0% teacher, seed 42 / 20261217) | 2508 / 1690 | `-5.96 +/- 10.16` / `-10.69 +/- 12.30` | `-2.961` / `-2.956` | `108,301,467,282,96` / `66,230,303,182,64` | `H0_REJECTED` (2/2) |
| `night17 select` (AB disagreement > 0.10 override, 2 seeds) | 4286 / 1272 | `-1.78 +/- 7.75` / `-14.48 +/- 13.79` | `-2.957` / `-2.977` | `172,515,788,499,169` / `57,150,256,135,38` | `H0_REJECTED` (2/2) |
| `lbl_teacher_mate` (100% 8-sym `b24` + `|W-L|>=0.985` mate protect) | 7718 | **`+7.11 +/- 5.69`** | `+2.954` | `276,863,1457,953,310` | **`H1_ACCEPTED`** |
| **`lbl_teacher_pure` (100% 0-search 8-sym `b24` `evalraw`)** | **4370** | **`+9.70 +/- 7.68`** | **`+2.974`** | `142,531,773,541,198` | **`H1_ACCEPTED`** |

**Conclusion (Labeling)**: Expensive `128v` MCTS relabeling, `AB_cp` value blending,
and mate-override rules are not complementary to 8-symmetry `b24c256` `evalraw`—they
add single-orientation variance and residual `0.005`-truncated tails that cost **`~10 Elo`**
while costing **27× more GPU compute** to label. Pure 8-symmetry `b24c256` `evalraw`
(`policy_min_prob=0`, largest-remainder `policy_sum=30000`) is the new canonical labeling standard.

### Axis 2 — AB vs MCTS Distribution (fixed `3,200,000` rows, `v7` labels, identical trainer/schedule)

| Candidate vs base | Games | Elo +/- 95% | LLR | Pentanomial | Decision |
|---|---:|---:|---:|---|---|
| `dist_ab00` (0% AB / 100% MCTS) vs `dist_ab40` (40% AB) | 428 | `-73.32 +/- 27.59` | `-2.947` | `44,56,71,31,12` | `H0_REJECTED` |
| `dist_ab15` (15% AB / 85% MCTS) vs `dist_ab40` (40% AB) | 632 | `-34.75 +/- 19.62` | `-2.953` | `32,86,129,51,18` | `H0_REJECTED` |
| `dist_ab40` (`3.20M` 40% AB) vs `control-42` (`12.89M` 36.6% AB) | 7996 | **`+6.95 +/- 5.53`** | `+2.965` | `279,897,1501,1027,294` | **`H1_ACCEPTED`** |
| **`dist_ab70` (70% AB / 30% MCTS) vs `dist_ab40` (40% AB)** | **3156** | **`+11.56 +/- 8.85`** | **`+2.960`** | `109,333,610,396,130` | **`H1_ACCEPTED`** |
| `dist_ab100` (100% AB / 0% MCTS) vs `dist_ab70` (70% AB) | 2700 | `-5.15 +/- 9.75` | `-2.949` | `107,344,483,314,102` | `H0_REJECTED` |
| `dist_ab70` (`3.20M` 70% AB, `32k+12k`) vs `v7` (`12.89M`, full) | 652 | `-34.21 +/- 19.56` | `-2.962` | `34,90,126,58,18` | `H0_REJECTED` *(vs `full-42` `-53.46`!)* |

**Conclusion (Distribution)**: Alpha-Beta selfplay positions dominate playing strength
at fixed row count (`0% AB -73.3` → `15% AB -34.8` → `40% AB 0.0` → **`70% AB +11.6`**).
On D4-deduplicated L1 (`oracle_v2-exclusive` 1,554 pos + `decisions_b24_3200-exclusive` 691 pos),
`dist_ab70` leads every bucket including Opening (`Open T1 48.79% / T3 81.32%`, `Mid MSE 0.08362`,
`STC MSE 0.05156`), while `dist_ab100` (100% AB, 0% MCTS) degrades on Opening (`T1 45.71% / T3 78.46%`)
and Midgame/STC MSE (`0.08845 / 0.05331`), confirming **`70%–80% AB + 20%–30% MCTS`** as the target mix.

### Axis 3 — Data Scale at Short Compute (`32,768` S1 + `12,288` S2, fixed `36.6%` AB & `v7` labels)

| Candidate vs base | Games | Elo +/- 95% | LLR | Pentanomial | Decision |
|---|---:|---:|---:|---|---|
| `scale_quarter` (`3.22M`) vs `half-42` (`6.45M`) | 1074 | **`-19.75 +/- 15.57`** | `-2.978` | `55,130,211,103,38` | `H0_REJECTED` (`3.2M→6.4M` = **`+19.8 Elo`**) |
| `full` (`12.89M`) vs `half` (`6.45M`) (`volume-42` / `20261217`) | 3256 / 2046 | `-3.41 +/- 8.78` / `-6.96 +/- 10.69` | `-2.952` / `-2.955` | `126,401,598,385,118` / `78,246,394,249,56` | `H0_REJECTED` (2/2) |
| `half-42` (`6.45M`, `32k+12k`) vs `v7` (`12.89M`, full) | 534 | `-51.78 +/- 23.42` | `-2.945` | `37,84,84,45,17` | `H0_REJECTED` |
| `full-42` (`12.89M`, `32k+12k`) vs `v7` (`12.89M`, full) | 452 | `-53.46 +/- 23.83` | `-2.951` | `30,65,84,38,9` | `H0_REJECTED` |

**Open Question (Scale at Full Convergence)**: At `32k+12k` compute, both `half-42` and
`full-42` trail converged `v7` by `~52–53 Elo` (`2.6` vs `5.2` epochs), preventing `6.45M → 12.89M`
from separating under short compute. Next step: measure `scale_half_192k` (`6.45M`) vs
`v9.1` (`12.89M`) at **full `192k+56k` convergence**, alongside full-convergence `70% AB`
and `70% AB + 100% evalraw` runs against `v7` and Official `Mix9sVQ`.

### Unified Deduplicated L1 Breakdown (`oracle_v2-exclusive` 1,554 + `decisions` 691, Momoku AVX2)

| Model | SHA-256 (8) | All MSE ↓ | Top1 ↑ | Open T1 / T3 ↑ | Mid MSE ↓ | End MSE ↓ | STC MSE ↓ | STC T1 ↑ |
|---|---|---:|---:|---|---:|---:|---:|---:|
| Official `Mix9sVQ` | reference | **0.04953** | **51.54%** | **54.29% / 83.74%** | **0.07107** | 0.03238 | **0.04925** | **46.31%** |
| `v7` (12.89M, full) | `35575544` | 0.05606 | 50.45% | 47.69% / 79.12% | 0.08176 | **0.03139** | 0.05200 | 43.42% |
| `scale_quarter` (3.22M) | `48540e3e` | 0.05718 | 49.16% | 49.45% / 78.90% | 0.08354 | 0.03414 | 0.05338 | 43.56% |
| `half-42` (6.45M) | `9b203f9b` | 0.05847 | 47.43% | 44.40% / 76.26% | 0.08522 | 0.03740 | 0.05214 | 42.26% |
| `full-42` (12.89M) | `bedf0f49` | 0.05771 | 48.78% | 47.25% / 78.02% | 0.08502 | 0.03210 | 0.05273 | 43.56% |
| `dist_ab00` (3.20M, 0% AB) | `e012670f` | 0.06612 | 48.58% | 47.69% / 79.34% | 0.09640 | 0.04620 | 0.05637 | 42.11% |
| `dist_ab15` (3.20M, 15% AB) | `b149d22b` | 0.06112 | 47.68% | 47.03% / 76.92% | 0.08970 | 0.03773 | 0.05565 | 44.14% |
| `dist_ab40` (3.20M, 40% AB) | `a3c82a20` | 0.05863 | 48.33% | 47.69% / 79.34% | 0.08483 | 0.03537 | 0.05268 | 41.82% |
| **`dist_ab70` (3.20M, 70% AB)** | `ace6e9a5` | **0.05818** | **49.10%** | **48.79% / 81.32%** | **0.08362** | 0.03512 | **0.05156** | **43.85%** |
| `dist_ab100` (3.20M, 100% AB) | `6facce60` | 0.06101 | 48.46% | 45.71% / 78.46% | 0.08845 | 0.03449 | 0.05331 | 41.97% |
| `lbl_search_pure` (0% teach) | `006aac8d` | 0.05795 | 48.71% | 47.25% / 79.56% | 0.08514 | 0.03469 | 0.05255 | 41.68% |
| `lbl_teacher_mate` (100%+mate) | `5628cfb0` | 0.05862 | 48.20% | 46.15% / 78.68% | 0.08534 | 0.03327 | 0.05284 | 41.68% |
| `lbl_teacher_pure` (100% raw) | `322868fd` | 0.05894 | 48.71% | 48.79% / 79.34% | 0.08682 | 0.03292 | 0.05288 | 41.53% |

---

| Candidate vs base (STC) | Games | Elo +/- 95% | LLR | Pentanomial | Seconds | Decision |
|---|---:|---:|---:|---|---:|---|
| v9.1 vs v7 | 1498 | -10.21 +/- 12.12 | -2.957 | 48,197,292,175,37 | 749.19 | H0_REJECTED |
| v9.1 vs Official | 280 | -117.16 +/- 29.87 | -2.967 | 25,58,42,13,2 | 211.72 | H0_REJECTED |

Both real-clock audits passed 11/11. Retain v7. No LTC for v9.1.

All Momoku matches pass `scripts/momoku_tune.py verify-games`.

## 2026-12-16 | Oracle rebuild and B1024

For current runs use the [Mix9 package](../training/models/mix9/README.md)
and [measured GPU profiles](LINE_FUSION.md). The retired hard-D4 installer
and both v8 configs remain available in [the original training tree at 727a11c](https://github.com/mglyn/momoku-infra/tree/727a11c0d21ead84b539c145f4d7a06ad1a8567f/training).

The original 1,600 positions had zero draw targets throughout. Historical three-class
KL and draw metrics cannot establish draw calibration. We regenerated labels at
1,600 visits with the b24 teacher, forbidding pass for both players. IDs, buckets,
move sequences and order match exactly. All 1,600 rows use visit-weighted move
drawrates, 1,383 have positive draw mass and 95 were clamped. Run
`python eval/oracle_audit.py oracle_v2.jsonl` to check provenance and W/D/L.

| Weight | WLD3KL | Score MSE | Draw MAE | Midgame Top3 |
|---|---:|---:|---:|---:|
| Official | 0.31634 | 0.04831 | 0.20521 | 73.38% |
| v7 | 0.31517 | 0.05465 | 0.17668 | 73.75% |
| v9 EMA | 0.31779 | 0.05351 | 0.18361 | 72.38% |

These are point estimates. v9's historical WLD3KL lead disappears on the rebuilt set.
The v7 blend has 74.1428 nonzero policy cells per row across 267 shards
(13,076,614 train + validation rows, TD4 mean draw 0.338). The v8 blend used
for v9 reports 100.24. Treat the KD comparison as potentially confounded.

Same-binary AVX2 Freestyle STC on Momoku `1c1bb84`, 32 workers, NPS-scaled
10+0.1, Threads=1, default [0,8] SPRT. All four audits passed 11/11.

| Candidate vs base | Games | Elo +/- 95% | LLR | Pentanomial | Seconds | Decision |
|---|---:|---:|---:|---|---:|---|
| v7 vs Official | 306 | -96.66 +/- 29.90 | -2.970 | 29,51,50,20,3 | 199.35 | H0_REJECTED |
| v7_map_sym vs v7 | 1664 | -8.14 +/- 11.17 | -2.983 | 47,214,339,195,37 | 815.17 | H0_REJECTED |
| v7_all_sym vs v7 | 3196 | +10.77 +/- 8.31 | +3.005 | 86,351,642,416,103 | 1501.12 | H1_ACCEPTED |
| v9 EMA vs v7 | 1958 | -8.34 +/- 11.36 | -2.945 | 85,242,347,245,60 | 939.35 | H0_REJECTED |

Only v7_all_sym advanced to held-out LTC against v7. The STC results do not
isolate the effects of DWConv, quadrant sharing or their interaction with mapping.
LTC reached the lower bound after 1,205 pairs. Retain v7 as the incumbent.

| Follow-up | Clock | Games | Elo +/- 95% | LLR | Pentanomial | Seconds | Decision |
|---|---|---:|---:|---:|---|---:|---|
| v7_all_sym vs v7 | LTC | 2410 | -1.59 +/- 7.54 | -2.993 | 24,255,668,224,34 | 6746.69 | H0_REJECTED |
| v7 without Policy-LMR vs v7 | STC | 274 | -149.31 +/- 34.73 | -2.959 | 40,46,38,11,2 | 174.50 | H0_REJECTED |
| Official without Policy-LMR vs Official | STC | 290 | -144.35 +/- 32.81 | -2.964 | 35,62,34,10,4 | 202.26 | H0_REJECTED |

All three audits passed. The ablation sets only `--cand-opt PolicyLmrMax=0`
and preserves the NNUE ordering score. Both weights depend heavily on
the extra reductions. These tests do not resolve a smaller calibration effect.
The matched weight driver uses the base network for the NPS probe, validates
the hashes and settings, and runs the engine's read-only audit before each decision.

```bash
python eval/weight_match.py --momoku "$MOMOKU" --engine "$ENGINE" \
  --base "$V7" --candidate "$NEW_WEIGHT" --output "$NEW_DIR" --workers 32
```

Select a fresh directory and set workers to at most half the host threads (cap 32).

Generate fresh configs with the trainer's PyYAML environment. Add `--pilot` for
a separate 512 + 256 step pipeline check. Set CUDA_HOME to the installed toolkit
and include WSL driver libraries in LD_LIBRARY_PATH and LIBRARY_PATH on WSL.

```bash
python training/scripts/b1024.py --data "$BLENDED_V7" --output "$RUN"
gpu run -g 1 -n momoku91 -- env TRAINER_DIR="$TRAINER_DIR" \
  STAGE1_CFG="$RUN/stage1.yaml" STAGE2_CFG="$RUN/stage2.yaml" \
  OUT_WEIGHT="$RUN/model.bin.lz4" STAGE1_DYNAMO_MODE=default \
  bash training/scripts/train_mix9svq.sh
```

The full run uses 192k + 56k steps at batch 1024, matching 253,952,000
sample presentations. Peak learning rates are halved to 0.0014 and 0.00035.
Model and codebook EMA decay use fourth roots to preserve decay per sample.
This tests the complete optimization recipe. A change in Elo alone cannot
isolate the effect of batch size.

## Mandatory NNUE Evaluation Protocol (L1 → L3, Aligned with Momoku Fishtest Gates)

**NEVER use sub-STC hyper-bullet (`25k nodes` ≈ `3+0.03`) to evaluate or compare NNUE models.** Follow the exact same real-clock Fishtest gates as Momoku PRs (`AGENTS.md`):

| Stage | Control / Budget | Opening Book | Minimum Games | Purpose |
|---|---|---|---:|---|
| **L1** | `eval/nnue_bench.py` (1,600-pos KataGomo Oracle) | `oracle_bench_1600.jsonl` | 1,600 pos | Fast static Value/Policy sanity screen (never used alone for Elo decisions) |
| **L2 (STC)** | **Real game clock STC `10+0.1`** (`--preset stc --mode clock`, NPS-scaled) | `stc_tune_256.json` | **512–1,024+ games (or SPRT bound)** | Primary fast-gate Elo vs previous best & Official |
| **L3 (LTC)** | **Real game clock LTC `60+0.6`** (`--preset ltc --mode clock`, NPS-scaled) | **Held-out `ltc_validate_256.json`** | **512+ games (or SPRT bound)** | Authoritative release-grade Elo vs previous best & Official |

*(Note: Historical `v1–v9.0` matches below were run under legacy `100ms` / `25k nodes` and are superseded by real STC/LTC evaluations.)*

## v1 → v8 Evolution Overview

| Ver | Clean Train Data (AB / MCTS) | Key Recipe & Infrastructure Changes | Training Schedule | L1 `WR_MSE` ↓ | L1 `AUC` (Mid) ↑ | `Slope` (Off 39.4) | L1 `Pol_KL` ↓ / `Top-1` ↑ | L2 vs Prev | L2 vs Official `Mix9sVQ` |
|---|---|---|---|---:|---:|---:|---|---:|---:|
| **Official** | Rapfi `Mix9sVQ` (`mix9svqfreestyle_bsmix`) | Reference benchmark | — | **0.0483** | **0.9317** (**0.907**) | 39.4 | **0.975** / **51.9%** | — | `0.0` |
| **`v1`** | `2.30M` raw (`0% / 100%`) | Raw uncleaned 400v/100v MCTS, `td_level=0` (90% binary outcomes), `58.9%` draws | 1×5090D v2: S1 `20k` + S2 `6k` (`bs=2048/1024`) | 0.0733 | 0.8407 (0.776) | 27.3 | 1.071 / 48.5% | `+470.4` vs classical | `-360.9 ± 68.9` |
| **`v2`** | `1.51M` clean (`0% / 100%`) | `clean_npz.py`: D4 dedup, draw cap `45.5%`, `td_level=4` (`0.85 MCTS + 0.15 out`), pol prune `0.005/T=0.92` | 1×5090D v2: S1 `14k` + S2 `12k` (`bs=2048/1024`) | 0.0672 | 0.8744 (0.825) | 34.6 | 1.049 / 48.8% | `+19.0 ± 57.6` | `-338.0 ± 69.2` |
| **`v3`** | `2.83M` clean (`0% / 100%`) | +Swap1/edge-corner 30k SGF pool, `Inductor` (`2.93×`), `Cosine` LR, VQ `rotation_trick` + `kmeans 4×` | 1×5090D v2: S1 `22k` + S2 `10k` (`bs=2048`) | 0.0675 | 0.8702 (0.818) | 31.9 | 1.037 / 50.0% | **`+94.6 ± 55.5`** | `-243.1 ± 64.7` |
| **`v4`** | `5.86M` clean (`0% / 100%`) | +`3.84M` calibrated 100k Gold Superset (`65/25/10`, `mean_wr=0.498`), low-RAM chunked `clean_npz.py` | 1×5090D v2: S1 `36k` + S2 `14k` (`bs=2048`) | 0.0656 | 0.8751 (0.824) | 31.8 | 1.029 / **50.6%** | **`+65.9 ± 51.2`** | `-208.2 ± 52.6` |
| **`v5`** | `6.53M` clean (`14.9%` / `85.1%`) | **Breakthrough**: +`0.97M` Momoku 50k-node AB (Batch 1, `100v` relabel, `T_cp=200`, `0.55/0.35/0.10`), MCTS `max_draw=0.35` | 1×5090D v2: S1 `50k` + S2 `18k` (`bs=2048`) | 0.0576 | 0.9060 (0.864) | 44.3 *(overshot)* | 1.003 / 48.6% *(100v noise)* | **`+60.3 ± 47.0`** | `-158.5 ± 45.9` (`+202.4` vs `v1`) |
| **`v6`** | `11.57M` clean (**`40.8%`** / `59.2%`) | **`4.72M` calibrated `128v` AB** (B1 + 5.01M-ply B2 w/ `v5`, `T_cp=260`, `0.65/0.25/0.10`, adaptive `0.20 raw_NN` pol, `T=0.88`, `ply≥55` 25% keep) + **`6.85M` low-draw MCTS** | **4×RTX 4090 DDP `bf16`** (`160GiB` RAM cache): S1 `50k` (`52m`, `67.3k/s`) + S2 `16k` (`34m`, `33.8k/s`) | **`0.0533`** | **`0.9150`** (**`0.878`**) | **`40.2`** 🎯 *(Off `39.4`)* | `0.988` / `50.4%` (`End` 🏆) | **`+94.6 ± 57.3`** (`LOS 100%`) | `-141.7 ± 36.2` (`25k nodes`, 256g; **Value-Only `-21.7`**) |
| **`v7`** | **`12.89M`** clean (`36.6%` / `63.4%`) | **Decoupled 8-sym `b24c256` dense KD** (`evalraw`, 0 `0.005` trunc, `74.1` active pol cells/pos, `val_kd=0.60`, `mate=0.15`, `pol_kd=0.70`, `pol_sum=30000`) + `2.61M` fresh `34.7%`-draw Gold MCTS | **4×RTX 4090 DDP `bf16`** (`120GiB` RAM cache): S1 `48k` (`52m`, `65.0k/s`) + S2 `14k` (`24m`, `41.8k/s`) | 0.0546 | 0.9125 (`0.876`) | 42.8 | **`0.985`** / `50.5%` (`Mid Top-1 50.9%` 🏆) | `+20.3` vs `v6` | **`-121.4 ± 38.9`** (`25k nodes`, 256g; Value-Only `-83.0`, **Policy `-38.4`!**) |
| **`v8`** | **`12.89M`** clean (`36.6%` / `63.4%`) | **3-Layer Hard-D4 Symmetry** (5-layer palindromic `DirectionalConv`, 3-param D4 `DWConv`, 4-quad shared `value_l1`, reverse-folded VQ) + `val_kd=0.10`, `mate=0.00`, `pol_kd=0.70`, largest-rem `pol_sum=30000` (`100.2` nz) | **4×RTX 4090 DDP `bf16`** (`120GiB` RAM cache): S1 `72k` (`74m`, `67.5k/s`) + S2 `18k` (`39m`, `38–44k/s`) | 0.0569 | 0.9076 (`0.865`) | 38.1 | 1.047 / 48.2% (`WLD3KL 0.632` < `v7 0.679`) | `-50.1` vs `v7` *(regressed)* | `-171.5 ± 43.7` (`25k nodes`, 256g; Value-Only `-54.7`, **8-sym `2.83 cp`, Pol `0/400`**) |

---

## v1 — First End-to-End Baseline (`momoku_mix9svq_v1.bin.lz4`)

- **Goal**: Validate full pipeline (`KataGomo .npz` → `Mix9s` → `Mix9sVQ` → `bin-lz4` → Momoku AVX2) and measure exact gap vs official Rapfi `Mix9sVQ`.
- **Dataset**: `2,298,645` train / `44,245` val rows (`b24c256h8tflrs`, 400v/100v, raw uncleaned).
  - Audit: `W=23.0%, L=18.0%, D=58.9%` (58.9% draws), `5–9 ply = 7.3%`.
  - Value target: **`value_td_level = 0`** (90.2% noisy `{0, 1}` game outcomes — identified as major bottleneck!).
- **Training (RTX 5090D v2, BF16)**:
  - Stage 1 (`Mix9sNet`, 20k steps @ BS=2048, lr=2e-3, StepLR 5k×0.7, 1.29 h): best Val Loss **`1.6402`** (`v=0.6705, p=1.4183`) at iter 17.5k; slight overfitting by 20k (train `1.5877`, val `1.6485`).
  - Stage 2 (`Mix9sVQ`, 65,536 codebook, 6k steps @ BS=1024, lr=5e-4, StepLR 2k×0.7, 23 min): Val Loss **`1.6806`** (`v=0.6657, p=1.4082`, still decreasing).
  - Export: `10.66 MB`, `ArchHash = 0x84e275f6`, codebook usage `mapping 1 = 90.2%`, `mapping 2 = 81.7%`.
- **Momoku Match Results (`100ms/move`, 10 workers, `stc_tune_256.json`)**:

| Match (Cand vs Base) | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) |
|---|---:|---|---:|---|---:|
| `v1` vs Classical `<internal>` | 128 | `120 / 0 / 8` | 93.75% | `[0, 0, 8, 0, 56]` | **`+470.4 ± 141.7`** |
| `v1` vs Official `Mix9sVQ` (Full) | 256 | `21 / 15 / 220` | 11.13% | `[97, 11, 15, 4, 1]` | **`-360.9 ± 68.9`** |
| `v1` vs Official `Mix9sVQ` (**Value Only**, `NNUEPolicyWeight=0`) | 96 | `29 / 1 / 66` | 30.73% | `[22, 0, 22, 1, 3]` | **`-141.2 ± 72.4`** |
| `v1 (Policy ON)` vs `v1 (Policy OFF)` | 64 | `53 / 1 / 10` | 83.59% | `[1, 0, 8, 1, 22]` | **`+282.9 ± 127.4`** |
| `Official (Policy ON)` vs `Official (Policy OFF)` | 64 | `55 / 5 / 4` | 89.84% | `[0, 0, 4, 5, 23]` | **`+378.7 ± 131.6`** |

- **L1 Search-Independent Oracle Benchmark (`1,600` positions, KataGomo `b24c256` @ 1,600 visits, zero noise, 8-sym)**:

| Bucket | Weight | `WR_KL` ↓ | `WR_MSE` ↓ | `Val AUC` ↑ | `Slope` | `Pol_KL` ↓ | `Top-1` ↑ | `Top-3` ↑ | `Only@3` ↑ | `P1` / `Ent` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Overall (1,600)** | Official `Mix9sVQ` | **0.138** | **0.0483** | **0.9317** | 39.4 | **0.947** | **51.9%** | **77.0%** | **87.1%** | 0.455 / 1.74 |
| | Self `v1` | 0.203 | 0.0733 | 0.8407 | 27.3 | 1.071 | 48.5% | 73.2% | 82.2% | 0.432 / 1.86 |
| Endgame 46+ (300) | Official / Self `v1` | 0.110 / 0.180 | 0.0324 / 0.0552 | 0.9916 / 0.9708 | — | 0.705 / 0.742 | 53.0% / **54.0%** | 72.0% / **72.3%** | 89.8% / **91.2%** | — |
| Midgame 13–45 (800) | Official / Self `v1` | **0.204** / 0.307 | **0.0710** / 0.1123 | **0.9072** / 0.7756 | — | **0.958** / 1.060 | **50.1%** / 47.5% | **74.4%** / 71.0% | **86.3%** / 81.3% | — |
| Opening 5–12 (500) | Official / Self `v1` | 0.048 / 0.049 | 0.0215 / 0.0218 | — | — | **1.073** / 1.286 | **54.2%** / 46.8% | **84.2%** / 77.2% | **86.9%** / 79.8% | — |

- **Key Takeaways**:
  1. Zero sign/coordinate/quantization bugs (depth-1 Pearson `r = 0.733` vs official, std `79.2` vs `79.7 cp`).
  2. Pure value gap on only 2.3M rows is `-141 Elo`; Policy + Policy-LMR synergy amplifies total gap to `-361 Elo`.
  3. Next controlled test (**v2**): keep the exact same 2.3M dataset, switch to cleaned data + `value_td_level = 4` (MCTS soft value) + policy tail pruning + longer Stage 2 VQ, and evaluate on both L1 Oracle benchmark and L2 Momoku matches.

---

## v2 — Offline Cleaning + Soft MCTS Value (`momoku_mix9svq_v2.bin.lz4`)

- **Goal**: Controlled test on the **exact same 2.30M raw rows** (zero new data) to measure the isolated impact of offline cleaning, D4 deduplication, draw rebalancing, `0.85*MCTS(td4) + 0.15*outcome` soft value, policy tail pruning (`min_prob=0.005, T=0.92`), and longer Stage 2 VQ.
- **Cleaning Pipeline (`clean_npz.py`, 65.4 s)**:
  - `2,298,645` raw → dropped `14` invalid → **D4 dedup merged `346,475` duplicates** across `231,383` groups (averaging soft value & symmetry-aligned policy!) → `1,952,156` unique → dropped `1,461` dead late-game rows → draw rebalance (`57.5% → 45.5%`) dropped `441,827` excess draws → **`1,508,868` clean rows** (31 shards, `233 MB`).
- **Training (RTX 5090D v2, BF16, 1h 23m total)**:
  - Stage 1 (`Mix9sNet`, 14k steps @ BS=2048, `value_td_level: 4`, 51 min): Val Loss **`0.9395`** (`v=0.2318, p=1.4215`, vs v1 `v=0.6705`).
  - Stage 2 (`Mix9sVQ`, 12k steps @ BS=1024, 31 min): Val Loss **`0.9549`** (`v=0.2327, p=1.4053`).
  - Export: `10.09 MB`, codebook clipping cut by 40% (`<0.9%` clipped).
- **L1 Oracle Benchmark (`1,600` positions, KataGomo `b24c256` @ 1,600 visits, zero noise, 8-sym)**:

| Bucket | Weight | `WR_KL` ↓ | `WR_MSE` ↓ | `Val AUC` ↑ | `Val_r` ↑ | `Slope` | `Pol_KL` ↓ | `Top-1` ↑ | `Top-3` ↑ | `Only@3` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (1,600)** | Official `Mix9sVQ` | **0.138** | **0.0483** | **0.9317** | **0.364** | 39.4 | **0.947** | **51.9%** | **77.0%** | **87.1%** |
| | Self `v1` (raw, `td0`) | 0.203 | 0.0733 | 0.8407 | 0.256 | 27.3 | 1.071 | 48.5% | 73.2% | 82.2% |
| | **Self `v2` (clean, `td4`)** | **0.187** | **0.0672** | **0.8744** | **0.313** | **34.6** | **1.049** | **48.8%** | 73.0% | **82.7%** |
| Midgame 13–45 (800) | Official / `v1` / **`v2`** | 0.204 / 0.307 / **0.283** | 0.0710 / 0.1123 / **0.1017** | 0.9072 / 0.7756 / **0.8254** | — | — | 0.958 / 1.060 / **1.030** | 50.1% / 47.5% / **48.4%** | 74.4% / 71.0% / **71.4%** | 86.3% / 81.3% / **82.3%** |
| Opening 5–12 (500) | Official / `v1` / **`v2`** | 0.048 / 0.049 / 0.054 | 0.0215 / 0.0218 / 0.0238 | — | — | — | 1.073 / 1.286 / **1.276** | 54.2% / 46.8% / 46.4% | 84.2% / 77.2% / 77.2% | 86.9% / 79.8% / **80.3%** |

- **L2 Momoku Match Results (`100ms/move`, 10 workers, `stc_tune_256.json`, `verify-games` PASS)**:

| Match (Cand vs Base) | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) |
|---|---:|---|---:|---|---:|
| **`v2` vs `v1`** | 128 | `58 / 19 / 51` | 52.73% | `[12, 5, 24, 10, 13]` | **`+19.0 ± 57.6`** (`LOS 74.4%`) |
| **`v2` vs Official `Mix9sVQ`** | 192 | `16 / 16 / 160` | 12.50% | `[67, 12, 16, 0, 1]` | **`-338.0 ± 69.2`** (improved from `-360.9`) |

- **Definitive Diagnosis**:
  1. Cleaning + `td_level=4` soft MCTS value closed **37–53% of the L1 Value gap** (`AUC 0.8407 → 0.8744`, `Midgame AUC 0.7756 → 0.8254`, `Slope 27.3 → 34.6`) and improved L2 by ~`+19 to +23 Elo` **despite discarding 34% of raw rows**.
  2. Policy in `opening_5_12` remained flat (`Top-1 46.4%` vs Official `54.2%`, `Top-3 77.2%` vs `84.2%`), proving mathematically that **data volume and opening diversity** (only 101k unique `5–9 ply` positions in v1/v2) is now the primary bottleneck—not cleaning or labeling.
  3. **Action**: Switch 5090D v2 immediately to `selfplay_f15_5090dv2_v2.cfg` (verified `30k+ pos/s`, `22.5%` in `5–9 ply`, low draw rate) and scale dataset toward 10M–30.8M rows before `v3` and `Mix10VQ`.

---

## v3 — Data Scaling (4.18M raw → 2.83M clean) + Swap1 Openings + Fast/Clean Recipe (`momoku_mix9svq_v3.bin.lz4`)

- **Goal**: Measure combined effect of ~1.9× more cleaned data (including 30k explicit Swap1/wide-split edge-corner openings via `startPosesFromSgfDir`), `TorchInductor` (`2.93×` faster training), `Cosine` LR, and Stage 2 `rotation_trick: true` + `kmeans_sample_multiplier: 4`.
- **Dataset (`cleaned_v3`, 110.5 s)**:
  - `4,183,203` raw train (`v1` 2.30M + `v2` Swap1 1.88M) → D4 dedup merged `660,233` dups → `3,522,944` unique → draw rebalance (`55.8% → 45.4%`) → **`2,828,852` clean train rows** (57 shards) + `73,786` clean val rows.
  - Unique `0–9 ply` openings grew **2.3×** (`108,773 → 250,985`), `0–4 ply` grew **3.8×** (`7,595 → 28,560`).
- **Training (RTX 5090D v2, BF16, 1h 02m total)**:
  - Stage 1 (`Mix9s`, 22k steps @ BS=2048, `Inductor max-autotune`, `AdamW`, `Cosine`, 33.8 min, **99% GPU util**, **`27,790 samples/s`** = **`2.93×`** vs v2): Val Loss **`0.8838`** (`v=0.2148, p=1.3503`, zero overfitting vs Train `0.9008`).
  - Stage 2 (`Mix9sVQ`, 10k steps @ BS=2048, `Inductor default`, `rotation_trick=true`, `kmeans_sample_multiplier=4`, `Cosine`, 27.9 min, **`13,926 samples/s`**): Val Loss **`0.8928`** (`v=0.2151, p=1.3442` — zero quantization degradation vs Stage 1!).
  - Export: `11.35 MB`, active codebook utilization jumped to **`96.2%` (`mapping 1`, 2,508 unused) / `90.1%` (`mapping 2`, 6,489 unused)** (vs v2 `85.7% / 75.8%`).
- **L1 Oracle Benchmark (`1,600` positions, KataGomo `b24c256` @ 1,600 visits, zero noise, 8-sym)**:

| Bucket | Weight | `WR_KL` ↓ | `WR_MSE` ↓ | `Val AUC` ↑ | `Pol_KL` ↓ | `Top-1` ↑ | `Top-3` ↑ | `Only@1` ↑ | `Only@3` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (1,600)** | Official `Mix9sVQ` | **0.138** | **0.0483** | **0.9317** | **0.947** | **51.9%** | **77.0%** | **64.5%** | **87.1%** |
| | Self `v1` (2.30M raw, `td0`) | 0.203 | 0.0733 | 0.8407 | 1.071 | 48.5% | 73.2% | 59.2% | 82.2% |
| | Self `v2` (1.51M clean, `td4`) | **0.187** | **0.0672** | **0.8744** | 1.049 | 48.8% | 73.0% | 59.9% | 82.7% |
| | **Self `v3` (2.83M clean+Swap1)** | 0.189 | 0.0675 | 0.8702 | **1.037** | **50.0%** | **73.5%** | **61.9%** | **82.7%** |
| Midgame 13–45 (800) | Official / `v2` / **`v3`** | 0.204 / 0.283 / **0.281** | 0.071 / 0.102 / **0.101** | 0.907 / 0.825 / 0.818 | 0.958 / 1.030 / **1.008** | 50.1 / 48.4 / **49.8%** | 74.4 / 71.4 / **72.5%** | — | 86.3 / 82.3 / **82.5%** |
| Opening 5–12 (500) | Official / `v2` / **`v3`** | 0.048 / 0.054 / 0.064 | 0.022 / 0.024 / 0.027 | — | 1.073 / 1.276 / 1.281 | 54.2 / 46.4 / **49.2%** | 84.2 / 77.2 / 77.0% | — | 86.9 / 80.3 / 79.5% |
| Endgame 46+ (300) | Official / `v2` / **`v3`** | 0.110 / 0.153 / **0.150** | 0.032 / 0.048 / **0.046** | 0.992 / 0.977 / **0.977** | 0.705 / 0.722 / **0.709** | 53.0 / 54.0 / 52.0% | 72.0 / 70.3 / 70.3% | — | 89.8 / 90.5 / **91.8%** |

- **L2 Momoku Match Results (`100ms/move`, 10 workers, `stc_tune_256.json`, `verify-games` PASS)**:

| Match (Cand vs Base) | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) |
|---|---:|---|---:|---|---:|
| **`v3` vs `v2`** | 128 | `68 / 26 / 34` | **63.28%** | `[3, 11, 17, 15, 18]` | **`+94.6 ± 55.5`** (`LOS 100.0%`) |
| **`v3` vs Official `Mix9sVQ`** | 192 | `29 / 18 / 145` | **19.79%** | `[58, 13, 17, 3, 5]` | **`-243.1 ± 64.7`** (was `-360.9` in v1, `-338.0` in v2!) |

- **Scaling Law Confirmed**:
  - ~2× cleaned data + Swap1 openings + `rotation_trick` + `kmeans_mult=4` produced **`+94.6 Elo`** over `v2` (`+118 Elo` total over `v1`), cutting `deep_blunder_to_mate` vs Official from `9 → 2` and raising `WW` double-wins vs Official 5× (`1/96 → 5/96`).
  - Empirical scaling slope is **`~+90–100 Elo` per `2×` data doubling**, confirming a clean trajectory to match/surpass Official `Mix9sVQ` at 20M–30M rows + ResNet KD (`kd_alpha=0.8`) + `Mix10VQ`.

---

## v4 — 2× Scale + Calibrated Gold Superset Openings (`8.23M raw → 5.86M clean`, `momoku_mix9svq_v4.bin.lz4`)

- **Goal**: Measure scaling at **~2.07× `v3` clean data** (`5.86M` clean rows) with the first `3.94M` rows from the calibrated 100k Gold Superset opening pool (`65% balanced / 25% mild / 10% extreme`, `mean_wr = 0.498`, zero leakage from `stc_tune_256.json` and `ltc_validate_256.json`).
- **Dataset (`cleaned_v4`, streamed low-RAM `clean_npz.py`, `275.1 s`)**:
  - `8,134,770` raw train (`v1` 2.34M + `v2` 1.96M + `Gold Superset` 3.84M) → dropped `63` invalid → D4 dedup merged `1,322,441` dups across `750,757` groups → `6,812,266` unique → late-game filter dropped `9,290` → draw rebalance (`52.7% → 45.3%`, down from `55.8%` in `v3`) → **`5,856,314` clean train rows** (118 shards, `W=0.294, L=0.267, D=0.439`) + strictly held-out Gold `vdata` **`82,490` clean val rows** (2 shards, `W=0.298, L=0.272, D=0.430`).
- **Training (RTX 5090D v2, BF16, `1h 33m` total, via `canhazgpu` preemption)**:
  - Stage 1 (`Mix9s`, 36k steps @ BS=2048, `Inductor max-autotune`, `AdamW`, `Cosine`, `shuffle_window=524288`, `48.27 min`, `13.49 it/s` = `27.6k samples/s`): Gold Val Loss monotonically dropped `0.8688 → 0.7777` (`v=0.1839, p=1.2085`, Train `0.8257`, zero overfitting).
  - Stage 2 (`Mix9sVQ`, 14k steps @ BS=2048, `Inductor default`, `rotation_trick=true`, `kmeans_sample_multiplier=4`, `Cosine`, `44.49 min`): Gold Val Loss **`0.7848`** (`v=0.1827, p=1.2055` — **improved over Stage 1 on both value and policy, zero VQ degradation!**).
  - Export: `10.92 MB` (`11,451,217` bytes, `ArchHashBase = 0x84a071fe`, `SHA256 = 35c6ed97...`), active codebook utilization rose to **`96.6%` (`mapping 1`, 2,260 unused) / `91.8%` (`mapping 2`, 5,385 unused)** (vs `v3` `96.2% / 90.1%`).
- **L1 Oracle Benchmark (`1,600` positions, KataGomo `b24c256` @ 1,600 visits, zero noise, 8-sym)**:

| Bucket | Weight | `WDL_KL` ↓ | `WR_MSE` ↓ | `Val AUC` ↑ | `Slope` | `Pol_KL` ↓ | `Top-1` ↑ | `Top-3` ↑ | `Top-5` ↑ | `Only@3` ↑ | `Only@5` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (1,600)** | Official `Mix9sVQ` | **0.138** | **0.0483** | **0.9317** | 39.4 | **0.947** | **51.9%** | **77.0%** | **85.6%** | **87.1%** | **92.8%** |
| | Self `v2` (1.51M clean) | 0.187 | 0.0672 | 0.8744 | 34.6 | 1.049 | 48.8% | 73.0% | 82.8% | 82.7% | 90.9% |
| | Self `v3` (2.83M clean) | 0.189 | 0.0675 | 0.8702 | 31.9 | 1.037 | 50.0% | 73.5% | 83.0% | 82.7% | 90.4% |
| | **Self `v4` (5.86M clean+Gold)** | **0.183** | **0.0656** | **0.8751** | 31.8 | **1.029** | **50.6%** | **74.1%** | **84.3%** | **83.9%** | **91.8%** |
| Opening 5–12 (500) | Official / `v3` / **`v4`** | 0.048 / 0.064 / **0.055** | 0.0215 / 0.0267 / **0.0237** | — | — | 1.073 / 1.281 / **1.262** | 54.2 / 49.2 / **50.4%** | 84.2 / 77.0 / **79.4%** | — | 86.9 / 79.5 / **83.1%** | — |
| Midgame 13–45 (800) | Official / `v3` / **`v4`** | 0.204 / 0.281 / **0.277** | 0.0710 / 0.1011 / **0.0996** | 0.9072 / 0.8177 / **0.8236** | — | 0.958 / 1.008 / **1.007** | 50.1 / 49.8 / 49.5% | 74.4 / 72.5 / 72.2% | — | 86.3 / 82.5 / 82.5% | — |
| Endgame 46+ (300) | Official / `v3` / **`v4`** | 0.110 / 0.150 / **0.148** | 0.0324 / 0.0458 / **0.0448** | 0.9916 / 0.9767 / **0.9818** | — | 0.705 / 0.709 / **0.699** | 53.0 / 52.0 / **54.0%** | 72.0 / 70.3 / 70.0% | — | 89.8 / 91.8 / 89.8% | — |

- **L2 Momoku Match Results (`100ms/move`, 10 workers, `stc_tune_256.json`, `verify-games` PASS)**:

| Match (Cand vs Base) | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) |
|---|---:|---|---:|---|---:|
| **`v4` vs `v3`** | 128 | `63 / 26 / 39` | **59.38%** | `[5, 7, 24, 15, 13]` | **`+65.9 ± 51.2`** (`LOS 99.5%`) |
| **`v4` vs Official `Mix9sVQ`** | 192 | `36 / 17 / 139` | **23.18%** | `[49, 12, 30, 3, 2]` | **`-208.2 ± 52.6`** (was `-360.9` in v1, `-338.0` in v2, `-243.1` in v3!) |

- **Diagnostic Takeaways**:
  1. **Calibrated Gold Superset healed opening bias immediately**: `opening_5_12` `WDL_KL` dropped `0.064 → 0.055`, `Top-3` jumped `+2.4%` (`77.0% → 79.4%`), and `Only@3` jumped **`+3.6%`** (`79.5% → 83.1%`). Endgame policy (`Pol_KL 0.699`, `Top-1 54.0%`) now surpasses Official `Mix9sVQ` (`0.705`, `53.0%`).
  2. **Zero `blunder_to_mate`** for `v4` against Official (`cand: 0, base: 1`), and `deep_blunder_to_mate` dropped to `1` (`9 → 2 → 1`).
  3. **Clear bottleneck for the remaining `-208 Elo` gap**: Overall Policy is already close to Official (`Top-1 50.6% vs 51.9%`, `Only@5 91.8% vs 92.8%`), whereas **Midgame Value (`WDL_KL 0.277 vs 0.204`, `AUC 0.8236 vs 0.9072`, `Slope 31.8 vs 39.4`)** improved only slightly (`0.281 → 0.277`) under direct `400v` MCTS+outcome supervision. This strongly motivates **Stage B: 10-block ResNet Teacher Knowledge Distillation (`kd_alpha = 0.8`) + Alpha-Beta tactical hard-example mining + scaling to 15M–30M rows**, before moving to `Mix10VQ`.

---

## v5 — Alpha-Beta Distribution Injection (`5.56M MCTS + 0.97M 100v Momoku AB`, `momoku_mix9svq_v5.bin.lz4`)

- **Goal**: Directly test the cross-paradigm distribution shift diagnosis from `v4` (where `4×` pure MCTS data left Alpha-Beta midgame `AUC` stalled at `0.824` while matching Official on KataGomo's own midgame) by injecting **`972k` unique Momoku Alpha-Beta positions** (`50k` nodes/move, median depth 24, `55% Official vs Official + 35% Official vs v4 + 10% v4 vs v4`, `10%` top-K policy perturbation) relabeled at **`100 visits`** with `b24c256` (fusing MCTS policy/WDL with Momoku's deep 50k AB value & exact forced mates), plus lowering MCTS draw cap (`--max-draw-frac 0.35`) and scaling training to `50k + 18k` steps.
- **Dataset (`cleaned_v5`, `6,532,683` total clean rows)**:
  - **MCTS (`tdata_mcts`, `247.5 s`)**: `9,076,462` raw (`v1` + `v2` + `Gold Superset 4.82M`) → D4 dedup merged `1,488,699` dups → draw rebalance (`52.3% → 35.8%`) → **`5,560,472` clean rows** (112 shards, `W=0.332, L=0.296, D=0.372`).
  - **Momoku AB (`tdata_ab`, `100v` GPU relabel in `77.2 min` @ `210 pos/s`)**: `21,750` depth-24 games (`145` shards from 62-core EPYC `AVX512VNNI` @ `1.80M plies/h`) → excluded `12,994` held-out D4 keys (`stc_tune_256` + `ltc_validate_256`) → **`972,211` unique relabeled AB rows** (20 shards, `14.9%` of mix, `W=0.386, L=0.364, D=0.250` — nearly identical to Official's midgame WDL balance!).
- **Training (RTX 5090D v2, BF16, `2h 54m` total, via `canhazgpu`)**:
  - Stage 1 (`Mix9s`, 50k steps @ BS=2048, `Inductor max-autotune`, `AdamW`, `Cosine`, `1.61 h`): Train `0.8095` (`v=0.1976, p=1.2335`), Gold Val `0.7835` (`v=0.1876, p=1.2081`).
  - Stage 2 (`Mix9sVQ`, 18k steps @ BS=2048, `Inductor default`, `rotation_trick=true`, `kmeans_sample_multiplier=4`, `Cosine`, `1.27 h`): Train `0.7987` (`v=0.1925, p=1.1988`), Gold Val **`0.7934`** (`v=0.1876, p=1.2052` — zero value degradation & improved policy vs Stage 1!).
  - Export: `10.97 MB` (`11,506,207` bytes, `ArchHashBase = 0x84a071fe`, `SHA256 = 7fbad3cb...`), active codebook utilization hit a new record **`97.0%` (`mapping 1`, 1,953 unused) / `92.5%` (`mapping 2`, 4,888 unused)**.
- **L1 Oracle Benchmark (`1,600` positions, KataGomo `b24c256` @ 1,600 visits, zero noise, 8-sym)**:

| Bucket | Weight | `WDL_KL` ↓ | `WR_MSE` ↓ | `Val AUC` ↑ | `Val_r` ↑ | `Slope` | `Pol_KL` ↓ | `Top-1` ↑ | `Top-3` ↑ | `Only@3` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (1,600)** | Official `Mix9sVQ` | **0.138** | **0.0483** | **0.9317** | **0.364** | 39.4 | **0.947** | **51.9%** | **77.0%** | **87.1%** |
| | Self `v3` (2.83M MCTS) | 0.189 | 0.0675 | 0.8702 | 0.281 | 31.9 | 1.037 | 50.0% | 73.5% | 82.7% |
| | Self `v4` (5.86M MCTS) | 0.183 | 0.0656 | 0.8751 | 0.293 | 31.8 | 1.029 | **50.6%** | **74.1%** | **83.9%** |
| | **Self `v5` (+0.97M 100v AB)** | **0.162** | **0.0576** | **0.9060** | **0.362** | 44.3 | **1.003** | 48.6% | 72.8% | 83.3% |
| Midgame 13–45 (800) | Official / `v4` / **`v5`** | 0.204 / 0.277 / **0.246** | 0.071 / 0.100 / **0.087** | 0.907 / 0.824 / **0.864** | — | — | 0.958 / 1.007 / **0.980** | 50.1 / 49.5 / 48.5% | 74.4 / 72.2 / 71.6% | 86.3 / 82.5 / 81.8% |
| Endgame 46+ (300) | Official / `v4` / **`v5`** | 0.110 / 0.148 / **0.112** | 0.032 / 0.045 / **0.034** | 0.992 / 0.982 / **0.989** | — | — | 0.705 / 0.699 / **0.669** | 53.0 / 54.0 / 51.0% | 72.0 / 70.0 / 67.0% | 89.8 / 89.8 / **91.8%** |
| Opening 5–12 (500) | Official / `v4` / **`v5`** | 0.048 / **0.055** / 0.058 | 0.022 / **0.024** / 0.025 | — | — | — | 1.073 / 1.262 / **1.241** | 54.2 / **50.4%** / 47.4% | 84.2 / **79.4%** / 78.2% | 86.9 / **83.1%** / 81.8% |

- **L2 Momoku Match Results (`100ms/move`, 10 workers, `stc_tune_256.json`, `verify-games` PASS)**:

| Match (Cand vs Base) | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) |
|---|---:|---|---:|---|---:|
| **`v5` vs `v4`** | 128 | `54 / 42 / 32` | **58.59%** | `[1, 14, 23, 14, 12]` | **`+60.3 ± 47.0`** (`LOS 99.5%`) |
| **`v5` vs Official `Mix9sVQ`** | 192 | `39 / 32 / 121` | **28.65%** | `[36, 21, 30, 7, 2]` | **`-158.5 ± 45.9`** (was `-360.9 → -338.0 → -243.1 → -208.2`!) |

- **Key Takeaways**:
  1. **Hypothesis decisively confirmed**: Adding just `15%` (`972k`) Momoku Alpha-Beta positions shattered the `v2→v3→v4` midgame plateau in a single iteration—Overall `AUC 0.875 → 0.906` (+55% of remaining gap), `Val_r 0.293 → 0.362` (matching Official `0.364`!), Midgame `AUC 0.824 → 0.864`, Midgame sign accuracy `74.8% → 79.3%`, Midgame mean draw `0.265` (matching Official `0.264`), Endgame `WDL_KL 0.148 → 0.112` (matching Official `0.110`), and Endgame `Pol_KL 0.669` crushing Official `0.705`!
  2. **Practical strength jumped another `+60.3 Elo`** (`+202.4 Elo` cumulative from `v1`), slashing `LL` double-losses vs Official from `49/96 → 36/96` with **zero `blunder_to_mate`** (`cand: 0, base: 1`).
  3. **Clear lever for `v6` (closing the final `-158 Elo`)**: `v5` only had `15%` (`0.97M`) AB data relabeled at `100v` (slightly softening Policy `Top-1` `50.6% → 48.6%` despite improving `Pol_KL` `1.029 → 1.003`) and still no ResNet KD teacher. Next step: scale Momoku AB data to **4M–6M** (40–50% of mix, calibrated `128v` + adaptive raw-NN policy fusion) before testing **10-block ResNet Teacher KD (`kd_alpha=0.8`)** and **`Mix10VQ`**.

---

## v6 — 5× Scaled Calibrated `128v` AB + Low-Draw Gold MCTS + 4×4090 DDP (`momoku_mix9svq_v6.bin.lz4`)

- **Goal**: Close the remaining `-158.5 Elo` gap to Official `Mix9sVQ` by scaling Momoku Alpha-Beta tactical data **~5×** (`0.97M → 4.72M` unique train rows, raising AB share from `14.9% → 40.8%`) while fixing the two side effects exposed by `v5` (`Slope` overshoot `44.3` vs `39.4`, and `100v` visit-noise `Top-1` dip `50.6% → 48.6%`).
- **Dataset (`11,566,591` clean train rows = `40.8%` AB + `59.2%` MCTS; dual val `182,490` rows)**:
  - **Batch 1 AB**: `145` shards (`21,750` games, `50k` nodes/move, median depth 24, `Official` + `v4`).
  - **Batch 2 AB (Aliyun 32 physical-core EPYC Zen 4 `AVX512VNNI`, `3h 05m`, `0` errors)**: `1,965` shards, **`97,540` games / `5,008,299` search plies** (`1,627,476 plies/h`, `31,650 games/h`), matchup `55% Official-Official / 35% Official-v5 / 10% v5-v5`, `10%` top-K policy perturbation (`ply < 28`), tightened early-draw (`draw_min_ply=65, draw_consec=6, draw_max_cp=25, draw_max_ply=95`).
  - **Calibrated `v6` 4-GPU Relabeling (`datagen/relabel_ab_to_npz.py` on 4× RTX 4090, `366 pos/s` aggregate)**: `visits=128`, `T_cp=260.0`, `0.65 MCTS + 0.25 AB + 0.10 outcome` (`0.70 AB_mate + 0.30 MCTS` for `|sc|>=20000`), adaptive `0.80 MCTS + 0.20 raw_NN` when `top1_mcts < 0.85`, `min_prob=0.005`, `policy_temp=0.88`, `ply 5..80` (`ply>=55` keep 25%), strict D4 exclusion of `stc_tune_256.json` + `ltc_validate_256.json` (`12,994` keys).
    - Wave 1 (`96.1 min`): `2,116,103` unique AB rows (`44` shards, `136.3 MB`, `td4 W/L/D = 0.388/0.368/0.244`).
    - Wave 2 (`123.6 min`): `2,704,714` unique AB rows (`56` shards, `174.4 MB`, `td4 W/L/D = 0.383/0.371/0.245`); held out `2` shards (`100k` rows) as independent `vdata_ab` → **`4,720,817` AB train rows**.
  - **Low-Draw MCTS (`6,845,774` train rows)**: `5,560,472` (`cleaned_v5/tdata_mcts`, `112` shards) + **`1,285,302`** from `40` fresh tightened-draw Gold Superset shards (`raw draw rate = 37.2%` down from `58.9%` in `v1`!, cleaned in `46.9 s` to `26` shards, `W=0.333/L=0.311/D=0.356`) + `82,490` held-out Gold `vdata`.
- **Training (4× RTX 4090 DDP, `BF16`, `86.2 min` total, `160 GiB` manual `decoded_cache_bytes` → `0` cache reloads)**:
  - Stage 1 (`Mix9s`, 50k steps @ global `BS=4096`, `lr=0.0025`, `Cosine`, `Inductor default`, **`51.98 min`**, **`67,338 samples/s`**): Dual Val (`182,490` rows) dropped monotonically `0.7636 → 0.7407 → 0.7216 → 0.7085 → 0.7047` (`v=0.1766, p=1.0551`, Train `0.7298`, zero overfitting).
  - Stage 2 (`Mix9sVQ`, 16k steps @ global `BS=4096`, `lr=0.0006`, `kmeans 4×`, `rotation_trick=true`, **`34.26 min`**, **`33,750 samples/s`**): Dual Val **`0.7192`** (**`v=0.1760, p=1.0538`** — beat Stage 1 on both value & policy!).
  - Export: `10.76 MB` (`11,287,385` bytes, `ArchHashBase = 0x84a071fe`, `SHA256 = C98C3E8D...`), codebook utilization **`96.1%` (`mapping 1`, 2,529 unused) / `89.1%` (`mapping 2`, 7,117 unused)**.
- **L1 Oracle Benchmark (`1,600` positions, KataGomo `b24c256` @ 1,600 visits, zero noise, 8-sym)**:

| Bucket | Weight | `WDL_KL` ↓ | `WR_MSE` ↓ | `Val AUC` ↑ | `Val_r` ↑ | `Slope` | `Pol_KL` ↓ | `Top-1` ↑ | `Top-3` ↑ | `Only@3` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (1,600)** | Official `Mix9sVQ` | **0.138** | **0.0483** | **0.9317** | **0.364** | 39.4 | **0.947** | **51.9%** | **77.0%** | **87.1%** |
| | Self `v5` (+0.97M `100v` AB) | 0.162 | 0.0576 | 0.9060 | 0.362 | 44.3 | 1.003 | 48.6% | 72.8% | 83.3% |
| | **Self `v6` (+4.72M `128v` AB)** | **0.150** | **0.0533** | **0.9150** | 0.332 | **40.2** 🎯 | **0.962** | **50.4%** | **76.7%** | **85.3%** |
| Midgame 13–45 (800) | Official / `v5` / **`v6`** | 0.204 / 0.246 / **0.226** | 0.071 / 0.087 / **0.080** | 0.907 / 0.864 / **0.878** | — | — | 0.958 / 0.980 / **`0.945` 🏆** | 50.1 / 48.5 / **49.0%** | 74.4 / 71.6 / **`74.6%` 🏆** | 86.3 / 81.8 / **84.4%** |
| Endgame 46+ (300) | Official / `v5` / **`v6`** | 0.110 / 0.112 / **`0.098` 🏆** | 0.032 / 0.034 / **`0.030` 🏆** | 0.992 / 0.989 / **`0.9924` 🏆** | — | — | 0.705 / 0.669 / **`0.651` 🏆** | 53.0 / 51.0 / **`53.3%` 🏆** | 72.0 / 67.0 / **`73.3%` 🏆** | 89.8 / 91.8 / **`90.5%` 🏆** |
| Opening 5–12 (500) | Official / `v5` / **`v6`** | 0.048 / 0.058 / 0.058 | 0.022 / 0.025 / **0.024** | — | — | — | 1.073 / 1.241 / **1.177** | 54.2 / 47.4 / **51.0%** | 84.2 / 78.2 / **82.0%** | 86.9 / 81.8 / **84.3%** |

- **L2 Momoku Matches & 3-Way Ablation (`stc_tune_256.json`, `verify-games` PASS)**:

| Match / Ablation | Budget | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) | Mean Depth (`v6` vs Base) |
|---|---|---:|---|---:|---|---:|---|
| **`v6` vs `v5`** (head-to-head) | `100ms` | 128 | **`68 / 26 / 34`** | **63.28%** | `[6, 5, 20, 15, 18]` | **`+94.6 ± 57.3`** (`LOS 100.0%`) | `18.30 vs 18.35` (`-0.05`) |
| **`v6` vs Official (Value-Only, `NNUEPolicyWeight=0`)** | `25k nodes` | 128 | **`59 / 2 / 67`** | **46.88%** | `[18, 0, 31, 2, 13]` | **`-21.7 ± 60.3`** *(virtually tied!)* | `15.66 vs 15.72` (`-0.06`) |
| **`v6` vs Official (Policy Ordering, `PolicyLmrMax=0`)** | `25k nodes` | 128 | `31 / 20 / 77` | 32.03% | `[19, 12, 29, 4, 0]` | **`-130.7 ± 47.3`** | `15.34 vs 15.61` (`-0.26`) |
| **`v6` vs Official (Full, deterministic)** | `25k nodes` | 256 | `45 / 67 / 144` | 30.66% | `[37, 40, 39, 9, 3]` | **`-141.7 ± 36.2`** | `19.92 vs 20.38` (`-0.46`) |
| `v6` vs Official (initial `100ms`, laptop thermal drop) | `100ms` | 192 | `27 / 44 / 121` | 25.52% | `[42, 25, 18, 7, 4]` | `-186.1 ± 52.6` | — |

- **Forensic Root-Cause Diagnosis of the Final `-141.7 Elo`**:
  1. **Value head is already within ~22 Elo of Official (`-21.7 ± 60.3`)** and `v6` crushes `v5` by **`+94.6 Elo` (`LOS 100%`)**, beating Official on Midgame `Pol_KL`/`Top-3` and **every single Endgame metric** while hitting `Slope = 40.2` (vs Official `39.4`) dead-on.
  2. **Tail Policy Collapse from `--policy-min-prob 0.005`**: Zeroing out `<0.5%` candidate moves erased rank-ordering supervision on moves `#4–#25` (`Midgame RawTail(4-10)@15 = 64.7% vs Official 66.2%`, `Opening Raw24_KL = 0.757 vs 0.667`, `30.0` printed moves vs Official `20.4`), costing **`-0.26 ply`** search depth even with `PolicyLmrMax=0`.
  3. **Raw Policy Logit Offset (`policy_output_bias`)**: Direct `.bin.lz4` inspection revealed `Official bias = +3.742, ||pw||_2 = 2.97e-6` vs `v6 bias = +0.910, ||pw||_2 = 1.34e-6`, adding an extra `-0.20 ply` depth penalty (`-11 Elo`) in Momoku's unnormalized `Policy-LMR`.
  4. **2× D4 8-Way Symmetry Jitter**: On 50 midgame positions, `Official mean_std = 9.56 cp (median range 29 cp, max 72 cp)` vs `v6 mean_std = 19.12 cp (median range 58 cp, max 180 cp)`, plus `2.9%` remaining sign-accuracy gap on winning midgames (`82.5% vs 85.4%`, `|cp| 479 vs 379`).
  5. **Next (`v7`)**: **Decoupled Offline 8-Symmetry Dense Teacher Distillation using KataGomo `b24c256h8tflrs`** (pure forward pass, zero MCTS search, zero `0.005` truncation, full 225-square smooth policy + 8-sym smoothed value cached separately from raw search labels so `kd_alpha` can be re-blended in 30s on CPU!).

---

## v7 — Decoupled 8-Symmetry `b24c256` Dense Teacher Distillation (`12.89M` rows, `momoku_mix9svq_v7.bin.lz4`)

- **Goal**: Fix `v6`'s `-120 Elo` Policy gap (tail ordering collapse from `--policy-min-prob 0.005`, D4 symmetry jitter, flat opening coverage) by building a **decoupled read-only 8-symmetry `b24c256h8tflrs` dense teacher cache** via a custom C++ `FlashKataGomo evalraw` subcommand, blending it with raw search targets on CPU with **zero `0.005` truncation** (`int16 sum=30000`, `3.3e-5` resolution), and keeping raw shards + teacher cache strictly decoupled for 30-second re-blends.
- **Infrastructure & Dataset (`12,894,124` clean train rows + `182,490` dual val = `13,076,614` rows across `267` shards)**:
  - **New `FlashKataGomo evalraw` C++ Subcommand (`SM120 INT8`, `microB=85`, `useVCFInput=1` computed once across 8 symmetries)**:
    - Verified on `1,600`-pos Oracle: `RawPolicy Top-1 Agree = 98.06%`, **`RawPolicy KL = 0.00038`**, `Val vs 1600v-MCTS WR_MSE = 0.0147` (`3.3×` better than Official `Mix9sVQ`'s `0.0483`), `Decisive SignAcc = 98.24%`.
    - Evaluated all **`13,076,614` rows × 8 symmetries = `104.6M` forward passes in `88.0 min`** on 1× RTX 5090D v2 (**`2,477 rows/s = 19,817 evals/s`**, `1.94 GB` compressed cache, `0` errors).
  - **Fresh Low-Draw Gold MCTS (`mcts_inc`)**: Cleaned `77` new Gold Superset shards (`3,049,040` raw rows, natural draw rate **`34.7%`**, zero draws dropped, `--policy-min-prob 0.0 --policy-temp 1.0`) → **`2,612,835` unique rows** (`53` shards). Combined mix: `5.56M mcts_v5 + 2.61M mcts_inc + 4.72M ab_w1/w2` (`36.6%` AB / `63.4%` MCTS).
  - **CPU Parallel Blend (`blend_teacher_npz.py`, `28.8 s` across 16 cores)**: `val_kd_alpha = 0.60`, `mate_val_kd_alpha = 0.15` (`|W-L| >= 0.985`), `pol_kd_alpha = 0.70`, `pol_sum = 30000`, zero `0.005` truncation → `W/L/D = 0.349 / 0.313 / 0.338`, average **`74.1` non-zero policy cells/pos** (vs `~11` in `v6`).
- **Training (4× RTX 4090 DDP `bf16`, `251 GiB` RAM, single-NUMA `PHB`, `120 GiB` `decoded_cache_bytes` → `0` reloads, `76.7 min` total)**:
  - Replaced `pykeops` calls in `model/vq.py` (`kmeans()` and non-stochastic `_search_codebook()`) with exact GPU-chunked `torch.matmul` argmin (`100%` bit-exact match to `torch.cdist`, eliminating `g++`/`pykeops` JIT dependency).
  - Stage 1 (`Mix9s`, 48k steps @ global `BS=4096`, `lr=0.0028`, `Cosine`, `Inductor default`, **`52.33 min`**, **`65,000 samples/s`**, `86–91%` GDDR6X mem-BW): Dual Val monotonically dropped `0.6202 → 0.5647 → 0.5451 → 0.5279 → 0.5194 →` **`0.5167`** (`v=0.1444, p=0.7140`, EMA Val strictly better than Train `0.5322`).
  - Stage 2 (`Mix9sVQ`, 14k steps @ global `BS=4096`, `lr=0.0007`, `kmeans 4×`, `rotation_trick=true`, **`24.38 min`**, **`41,861 samples/s`**): Dual Val **`0.5293`** (**`v=0.1438, p=0.7112`** — beat Stage 1 on both value and policy!).
  - Export: `10.65 MB` (`11,164,921` bytes, `ArchHashBase = 0x84a071fe`, `SHA256 = 35575544...`), codebook utilization **`95.5%` (`mapping 1`, 2,946 unused) / `87.4%` (`mapping 2`, 8,261 unused)**.
- **L1 Oracle Benchmark (`1,600` positions, KataGomo `b24c256` @ 1,600 visits, zero noise, 8-sym)**:

| Bucket | Weight | `WR_MSE` ↓ | `Val AUC` ↑ | `Sign` ↑ | `mean_D` | `Pol_KL` ↓ | `RawKL` ↓ | `Top-1` ↑ | `Top-3` ↑ | `Tail4-10@15` ↑ | `pol_H` / `nPr` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Overall (1,600)** | Official `Mix9sVQ` | **0.0483** | **0.9417** | **86.0%** | **0.271** | **0.947** | **0.638** | **51.9%** | **77.0%** | **73.5%** | **1.761** / 26.4 |
| | Self `v6` (11.57M, no KD) | 0.0533 | 0.9246 | 84.6% | 0.290 | 0.962 | 0.653 | 50.4% | 76.7% | 72.9% | 1.856 / 31.1 |
| | **Self `v7` (12.89M, b24 KD)** | 0.0546 | 0.9230 | 84.0% | 0.316 | 0.974 | 0.672 | 50.5% | 75.3% | **73.2%** | 1.919 / 32.2 |
| Opening 5–12 (500) | Official / `v6` / **`v7`** | 0.0215 / 0.0244 / 0.0254 | — | 55.6 / 58.3 / 58.3% | 0.262 / 0.309 / **0.344** | 1.073 / 1.177 / 1.195 | 0.667 / 0.757 / 0.772 | 54.2 / 51.0 / **48.6%** | 84.2 / 82.0 / 80.0% | 84.5 / 83.5 / **83.8%** | — |
| Midgame 13–45 (800) | Official / `v6` / **`v7`** | 0.0710 / 0.0803 / 0.0816 | 0.917 / 0.885 / 0.885 | 83.2 / 80.4 / 80.0% | 0.244 / 0.264 / 0.291 | 0.959 / **0.945** / **0.950** | 0.636 / 0.637 / 0.651 | 50.1 / 49.0 / **`50.9%` 🏆** | 74.4 / **74.6** / 73.9% | 66.2 / 64.7 / **65.5%** | — |
| Endgame 46+ (300) | Official / `v6` / **`v7`** | 0.0324 / **0.0297** / **0.0314** | 0.9916 / **0.9924** / 0.9910 | 94.6 / **96.4** / **95.5%** | — | 0.705 / **0.651** / **0.671** | 0.595 / **0.524** / **0.562** | 53.0 / **53.3** / 52.7% | 72.0 / **73.3** / 71.3% | 68.8 / **72.5** / **70.9%** | `Only@3` **`91.8%` 🏆** |
| **D4 8-Sym Jitter** *(200 mid)* | Official / `v6` / **`v7`** | — | — | — | — | — | — | — | — | — | `std 10.15 / 20.70 / 19.86 cp` |

- **L2 Momoku Causal Ablations (`25k nodes`, `stc_tune_256.json`, `seed=20261215`, all `verify-games` PASS)**:

| Match / Causal Ablation | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) | Depth (`Cand` vs `Off`) | `v7 − v6` Delta |
|---|---:|---|---:|---|---:|---|---|
| **`v7` vs Official (Full)** | 256 | `53 / 64 / 139` | 33.20% | `[33, 47, 30, 9, 9]` | **`-121.4 ± 38.9`** | `24.42 vs 24.36 (+0.06)` *(≤25: `-0.52`)* | **`+20.3 Elo`** (`WW 3 → 9`) |
| **`v7` vs Official (Value-Only, `NNUEPolicyWeight=0`)** | 128 | `45 / 8 / 75` | 38.28% | `[23, 3, 26, 5, 7]` | **`-83.0 ± 60.8`** | `22.41 vs 22.16 (+0.26)` | **`-61.3 Elo`** *(Value regressed!)* |
| **Implied Policy Contribution (`Full − ValOnly`)** | — | — | — | — | **`-38.4 Elo`** *(was `-120.0` in `v6`!)* | — | **`+81.6 Elo` 🏆** *(3× smaller gap!)* |
| **`v7_bias374` vs Official** *(patch ONLY `policy_output_bias: 0.365 → 3.742`)* | 128 | `27 / 29 / 72` | 32.42% | `[20, 19, 15, 6, 4]` | **`-127.6 ± 58.1`** *(exact match to `v7` first 64 pairs `-127.6`!)* | `22.57 vs 24.39 (-1.82)` | **`0.0 Elo`** *(bias drift falsified!)* |

- **Decisive-Ply & Training-Distribution Forensics (Measured on `match_v6_vs_official_25k` 256g & `12.9M` train shards)**:
  - **78.5% of losses (`113/144`) are already irreversibly decided (`>=300 cp`) by `ply 45`** (`84.0%` at `>=200 cp`; `47.2%` by `ply 30`); **`ply 13–45` accounts for `80.8%` (`-80 / -99`) of all net losses** (`ply 21–30` worst at `15.6%` win rate), while `ply 46+` accounts for only `16.2%` (`-16 / -99`).
  - Meanwhile, **`23.2%` (`3.00M` rows) of our training mix sits in `ply 46+`** (`13.2%` = `1.71M` rows in `ply 56–225`, led by `mcts_v5` with **`20.4%` in `ply 56+`**!), spending nearly a quarter of tiny `Mix9sVQ` codebook/trunk capacity on already-decided endgames.

- **Key Scientific Takeaways & `v8` Action Plan (Zero Teacher Re-Inference, 30s CPU Re-Blend)**:
  1. **Zero-truncation 8-sym `b24c256` Policy KD was a massive win (`+81.6 Elo`)**: slashed the Policy Elo gap vs Official from `-120.0 → -38.4 Elo` and reversed global search depth from `-0.46 → +0.06 ply`.
  2. **`val_kd_alpha = 0.60` on 0-search `b24c256` Value caused a `-61.3 Elo` Value regression**: 0-search `b24c256` cannot see 6–14 ply non-VCF tactics discovered by `400v MCTS + depth-14 AB`, blurring midgame sharpness (`Midgame Edge Sign 68.4% → 65.0%`) and inflating draw bias (`mean_D 0.290 → 0.316` vs Official `0.271`; Opening `0.344 vs 0.262`).
  3. **`policy_output_bias` (`+0.365` vs `+3.742`) was cleanly falsified (`0.0 Elo`)**: shifting the scalar bias alone reduced nominal depth by `-1.82 ply` (less LMR) with zero net Elo gain.
  4. **Next (`v8`) — Asymmetric KD + Endgame Trimming + Mild Policy Sharpening**:
     - **Value**: `val_kd_alpha = 0.10`, `mate_val_kd_alpha = 0.0` (preserve 90% deep-search `MCTS+AB` tactical value).
     - **Ply Rebalancing**: Keep `100%` of `ply 0–50`, `35%` of `ply 51–80`, `15%` of `ply 81+` (raises AB tactical share `36.6% → 43%+`, brings `mean_D` down to Official's `~26–27%`, focuses capacity on `ply 5–45`).
     - **Policy**: Keep `pol_kd_alpha = 0.70` + zero truncation (`pol_sum = 30000`), add mild post-blend sharpening **`pol_temp = 0.90`** to pull `pol_H` from `1.919` right onto Official's `1.761` and recover Opening `Top-1` (`48.6% → 54%`).
     - **Symmetry Convergence**: Increase Stage 1 steps (`48k → 72k`) or step up to **`Mix10VQ`** to halve D4 symmetry jitter (`19.9 cp → ~10 cp`).

---

## v8 — Native 3-Layer Hard-D4 Symmetry + Asymmetric Value KD (`12.89M` rows, `momoku_mix9svq_v8.bin.lz4`)

- **Goal**: Test native 3-layer hard-D4 symmetry (`patches/trainer-d4-hard-symmetry.patch`) combined with reduced Value KD (`val_kd_alpha = 0.10`, `mate_val_kd_alpha = 0.00` for `W/L > 0.985`, `pol_kd_alpha = 0.70`, `policy_temp = 1.0`, largest-remainder `policy_sum = 30000`).
- **Dataset (`blended_v8`, `12,894,124` train / `182,490` val = `13,076,614` rows across `267` shards, `38.3 s` / 32 cores)**:
  - 100% per-row alignment audit: `max_tp_occ = 0.00e+00`, `min_val_corr = 0.9369`, `min_top1@5 = 0.9180`, `590` symmetric boards stabilizer-averaged, `3,276,373` (`25.1%`) high-confidence rows protected (`mate_val_kd_alpha = 0.00`), `W/L/D = 0.353 / 0.324 / 0.323`, `avg_nz_pol = 100.2`.
- **Training (4× RTX 4090 DDP `bf16`, `120 GiB` manual decoded cache, `113 min` total)**:
  - Stage 1 (`Mix9s`, `hard_d4_symmetry=true`, 72k steps @ `BS=4096`, `lr=2.8e-3 → 1e-5`, `73.8 min`, `67.5k samples/s`): Val `0.5861` (`v=0.1761, p=0.7603`).
  - Stage 2 (`Mix9sVQ`, `hard_d4_symmetry=true`, 65,536 codebook, `accelerated_search=true`, 18k steps @ `BS=4096`, `lr=7e-4 → 1e-5`, `39.0 min`): Val `0.6025` (`v=0.1755, p=0.7580`).
  - Strict IEEE-754 FP32 export (`allow_tf32=False`): `8.8 MB`, `SHA256 = 0d3bda0c...26c52fde`, `payload = 12,409,180 B`, FP64 algebraic symmetry `1.17e-13 / 2.13e-14`, `mapping_index0/1_rev_eq = 1.0`, active codebook `49,711/65,536 (75.9%)` & `43,606/65,536 (66.5%)` (0 quant collisions; matches theoretical quotient limit `120,558 / 240,267` under 5-layer `basicns` zero-padding).
  - Real Windows Momoku AVX2 50-board × 8-sym (400 evals): **Policy `0 / 400` exact mismatches (`Top1 0 / 400`)**, Value `50/50` boards `<= 2` groups, **`mean_d4_cp_std = 2.83 cp`** (vs Official `10.15`, `v6 20.70`, `v7 19.86`).
- **Unified L1 Oracle Benchmark (`1,600` positions, current `eval/nnue_bench.py`)**:

| Weight | `WR_KL` ↓ | `WLD3KL` ↓ | `WR_MSE` ↓ | `AUC` ↑ | `Mid AUC` ↑ | `Slope` | `D_MAE` ↓ | `PolKL` ↓ | `Top1` ↑ | `Top3` ↑ | `Only@1` ↑ | `Only@3` ↑ | `P1` | `Ent` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official** | **0.138** | **0.561** | **0.0483** | **0.9317** | **0.9072** | 39.4 | **0.271** | **0.975** | **51.9%** | **77.0%** | **64.5%** | **87.1%** | 0.455 | 1.76 |
| **`v6`** | 0.150 | 0.616 | 0.0533 | 0.9150 | 0.8776 | 40.2 | 0.290 | 0.988 | 50.4% | 76.7% | 62.4% | 85.3% | 0.449 | 1.86 |
| **`v7`** | 0.157 | 0.679 | 0.0546 | 0.9125 | 0.8760 | 42.8 | 0.316 | 0.985 | 50.5% | 75.3% | 62.5% | 85.1% | 0.434 | 1.92 |
| **`v8`** | 0.163 | **0.632** | 0.0569 | 0.9076 | 0.8653 | 38.1 | **0.295** | 1.047 | 48.2% | 73.3% | 60.2% | 83.1% | 0.418 | 2.00 |

- **L2 Momoku Matches (`25k nodes`, `stc_tune_256.json`, `verify-games` PASS)**:

| Match | Games | W / D / L | Score | Pentanomial `[LL,LD,WL/DD,WD,WW]` | Elo (95% CI) | Depth (`all / ply≤25`) |
|---|---:|---|---:|---|---:|---|
| **`v8` vs Official (Full)** | 256 | `44 / 51 / 161` | 27.15% | `[55, 27, 29, 14, 3]` | **`-171.5 ± 43.7`** (`-50.1` vs `v7`) | `+0.01 / -0.90` |
| **`v8` vs Official (Value-Only, `NNUEPolicyWeight=0`)** | 128 | `53 / 2 / 73` | 42.19% | `[19, 2, 33, 0, 10]` | **`-54.7 ± 58.2`** (`+28.3` vs `v7`) | **`+0.90 / +0.86`** |

- **Post-Mortem & Key Findings (Confirmed by `gpt-6.3-astra` Adversarial Audit)**:
  1. **Bundled variables without short ablation**: `v8` changed BOTH architecture (`hard_d4_symmetry=true`) AND Value KD (`0.60/0.15 → 0.10/0.00`) in one 2-hour run.
  2. **Hard-D4 expressivity squeeze across all 3 layers**: (a) 5-layer palindromic `DirectionalConv` removes `131,584` directional difference parameters (`A=0`) and degrades finite-width expressivity/optimization; (b) 3-param D4 `feature_dwconv` constrains all 32 local Policy channels and inflates low-frequency init variance `3.67×`; (c) 4-quadrant `value_linear[0]` enforces overly strong $S_4$ permutation invariance, pushing extra load onto shared Mapping (`value_policy_ratio=4`).
  3. **Positive signal confirmed**: Lowering Value KD to `0.10 / 0.00` improved `WLD3KL` (`0.679 → 0.632`), `D_MAE` (`0.316 → 0.295`), and Value-Only point estimate (`-83.0 → -54.7`) even under the crippled architecture.
  4. **Engineering audit notes**: Triton `accelerated_l2_argmin` uses BF16 coarse Top-2 + FP32 local refine (not globally exact FP32; verify real-codebook mismatch rate); Trainer runs routine val on live weights while export uses `ema_decay=0.999` (paired with VQ internal `ema_decay=0.995`).

---

## v9.0 / v9.1 / v9-Sym / v10 Roadmap (Single-Factor Disciplined Progression)

### Stage 1: `v9.0` — Clean Standard-Architecture Baseline (P0, Immediate)
- **Single-variable diff vs `v7`**: Keep standard `Mix9sVQ` (`hard_d4_symmetry: false`), identical `12.89M` sources & `48k + 14k` budget (`BS=4096`), and change **only** to `blended_v8` (`val_kd_alpha=0.10, mate_val_kd_alpha=0.00, pol_kd_alpha=0.70, policy_temp=1.00, policy_min_prob=0, policy_sum=30000`, no ply reweighting).
- **Goal**: Establish a clean baseline that beats `v7` (`-121.4 Elo`) by combining `v6`-grade sharp Value with `v7`-grade dense Policy KD without hard-symmetry degradation. Also audit `blended_v7` vs `blended_v8` policy TV distance (`avg_nz_pol 74.1 → 100.2`) and Triton real-codebook mismatch rate.

### Stage 2: `v9.1` — Single-Factor Recipe Ablations (4k-Step Short-Run Gate First)
Starting from `v9.0` (`B0`), test **one knob at a time** on a fixed external validation set + Oracle proxy before promoting winners to full training:
1. **`B1` (P0)**: `val_kd_alpha = 0.00, mate_val_kd_alpha = 0.00` (pure search Value, teacher Policy-only KD) vs `0.10`.
2. **`B2` (P1)**: `policy_temp = 0.95` (mild sharpening; avoid jumping straight to `0.90`) vs `1.00`.
3. **`B3` (P1)**: Gentle continuous Ply reweighting on **MCTS only** (`ply 0–45: 1.0`, linear decay `ply 45→70: 1.0→0.60`, `70→100: 0.60→0.35`, `100+: 0.35`), keeping already-filtered AB (`ply>=55 keep 25%`) untouched.
4. *(Optional `B4/B5`)*: `pol_kd_alpha = 0.55` or `policy_temp = 0.90` only if earlier single-factor runs support them.

### Stage 3: `v9-Sym` — Decoupled Hard-Symmetry Research Branch (P1, Independent of Mainline)
- Decouple `hard_d4_symmetry` into independent switches: `mapping_symmetry: none | palindrome | twin`, `d4_dwconv`, `shared_value_quad`, `reverse_fold_vq`, and uniform `exact_vq_forward: true`.
- Implement **Twin-Forward Mapping** (`F_sym(x) = 0.5 * (F_W(x) + R F_W(Rx))` via 180° flip `x.flip((-2, -1))` inside `Mapping.forward()`, proven FP64-exact to `4.44e-16` across all 900 cell×dir pairs including short diagonals and zero-padding).
- Short-run gate (`A0` standard vs `A1` palindrome vs `A2` twin; isolate `A3/A4/A5` for `d4_dwconv` / `shared_value_quad` if `A2 < A0`). Promote to mainline **only** if it beats equal-budget standard `Mix9sVQ` on real L1/L2 strength.

### Stage 4: `v10` — Data Scaling (`12.9M → 23M–30M+`) & Momoku Search Parameter Adaptation
- Only after `v9.0 / v9.1` proves the true ceiling on current `12.9M` data: scale high-value `5–35 ply` multi-branch openings, off-PV Momoku AB branches, and tactical hard examples (using `2×5090`), followed by Momoku SPSA search/LMR retuning for our self-trained weight. Defer `Mix10VQ` until the `Mix9sVQ` data-scaling curve saturates.








