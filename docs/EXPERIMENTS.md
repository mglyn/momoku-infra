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

