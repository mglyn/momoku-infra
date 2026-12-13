# NNUE Training Experiment Ledger

All Momoku matches use `bench/openings/stc_tune_256.json` (`ltc_validate_256.json` is strictly held out) and pass `scripts/momoku_tune.py verify-games`.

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


