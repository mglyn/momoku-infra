# NNUE Knowledge Base & Experiment Ledger

This ledger is the single source of truth for **verified empirical findings, active recipes, audited single-variable ablations, and retired/falsified ideas** for Momoku's 15×15 Freestyle Gomoku **Mix9s → Mix9sVQ** NNUE models.

> **Core Scientific Rule**: Never judge target-label or data-shaping changes by training/validation loss on the modified dataset. Smoothing sharp tactical targets artificially lowers training loss while making the engine weaker. Every decision below is governed strictly by external ground truth:
> 1. **Track 1 (`eval/model_checkup.py`)**: Weight anatomy + frozen 1,600-position high-visit (`1,600v`) KataGomo MCTS Oracle Value/Policy X-Ray + **Track 1C 3-Gap Diagnostic Slices** (sharpness `|v|`, `13-30` VCT/balanced, opening `5-12`, and board-geometry `cheb<=4` / `cheb>=5`).
> 2. **Track 2 (`eval/model_checkup.py --with-arena`)**: Order-preserving **white-box Alpha-Beta arena** (disabling Momoku's scale-sensitive `PolicyLmr`, `Razor`, `Futility`, and narrow `Aspiration` so NNUE quality is decoupled from frozen Official-Mix9 search heuristics):
>    - Fast local screening: `--arena-mode nodes --nodes 50000` (or `200000` for deeper tactics).
>    - Authoritative deep white-box check: **`--arena-mode clock --arena-tc 20+0.2`** (`500` games = `250` pairs on `stc_tune_256.json`), which eliminates both shallow-horizon distortion and Official-Mix9 search-heuristic coupling.
> 3. **Release Gates (`momoku_tune.py match`)**: Real game-clock Pentanomial SPRT (`STC 10+0.1` on `stc_tune_256.json`, held-out `LTC 60+0.6` on `ltc_validate_256.json`) with `verify-games: PASS` and `0` faults.

---

## 1. Verified Core Principles (Mix9s → Mix9sVQ, 15×15 Freestyle)

### 1.1 Training & Optimization
1. **`ema_decay = 0.9999` (mandatory, `+20 to +35 Elo`, >99.95% LOS)**: Effective smoothing window of `10k` steps absorbs `BS=2048` gradient noise; dropping to `0.999` (`1k` window) loses `-34.9 Elo` H2H (`-20.4` vs Official).
2. **Stage 1 `BS = 2048` (`+22 to +31 Elo`, 97.9% LOS)**: Continuous feature learning benefits strongly from higher update frequency (`400k × 2048` beats `200k × 4096` by `+21.6` H2H / `+30.8` vs Official). With `FullStepGraphRunner` (`~150–175 it/s`), `BS=2048` has negligible wall-time overhead.
3. **Stage 2 `BS = 8192` + `rotation_trick = false` (`+11 to +17 Elo`, 87.9% LOS)**: Straight-through VQ (`rotation_trick=false`) beats `rotation_trick=true` by `+11.1` H2H / `+16.7` vs Official and avoids dynamic-bucket recompilation stalls.
4. **`lr_scheduler: cosine` vs `step(×0.9)` (`+32 Elo` @ 50k white-box)**: `step(2k, ×0.9)` over `40k` Stage 2 steps terminates at `LR = 1.22e-4` (`12.2%` of initial LR — never finishes cooling), leaving `~12,000` dead VQ codebook entries (`T1_orig15m`: `-111.4 Elo`). Switching solely to `--lr-scheduler cosine` (`abl8_orig`) cools smoothly to the trainer default `eta_min = 1e-5`, halves dead VQ codes (`11,987 → 6,070`), lifts midgame Value (`Sp 31-45: 0.8024 → 0.8238`), endgame Policy (`46+ Top-1: 48.7% → 53.7%`), and gains **`+31.9 Elo`** @ 50k white-box (`-111.4 → -79.5`). *(Note: earlier coupled `20+0.1` clock tests showed a noisy `-3.5 ± 20.6` H2H tie, masked by raw-logit Policy-LMR coupling.)*
5. **`value_policy_ratio` (`4 → 2`: `+34.1 Elo` @ 50k white-box)**: Upstream Rapfi `mix9net-*.yaml` configs omit `value_policy_ratio` and use the trainer code default **`1` (`1:1`, `value_lambda = 1.0, policy_lambda = 1.0`)**. Copying `value_policy_ratio: 4` from `mix10vq-f15.yaml` starved Mix9's Policy head to `0.40` vs `1.60` in the shared 64-dim line feature table and 65,536 VQ codebook. Changing solely `4 → 2` (`0.40 → 0.667`, `+67%` Policy weight) jumped 15M from **`-79.5 → -45.4 Elo`** @ 50k white-box (`+15.7` H2H vs `abl8_orig`), beating even the old-recipe 30M model (`v9_30m`, `-72.2`) with half the data. *(Testing `vpr = 1` is the active follow-up.)*

### 1.2 Dataset Composition & Value/Policy Target Decoupling
1. **50/50 MCTS + Alpha-Beta Mix**: Pure MCTS plateaus on sharp Alpha-Beta midgame tactics; combining `50%` 400v MCTS + `50%` 50k-node Momoku AB selfplay covers both global strategy and sharp forcing lines.
2. **No Global Hard D4 Deduplication (`+14 Elo`, 91.5% LOS)**: Natural selfplay revisit frequency acts as a Bayesian prior over high-leverage openings and recurring joseki. Enforce **only** 8-symmetry held-out evaluation exclusion (`stc_tune_256.json`, `ltc_validate_256.json`, `oracle_bench_1600.jsonl`) plus online random D4 symmetry during training.
3. **AB Value Must Use `dynamic_value_lambda` + `WinrateModel(T=200, mate=20000)` (`+26 to +55 Elo`, 99.0% LOS)**: Smoothly anneals search/outcome weighting across game phase and keeps centipawn scale aligned with Momoku (`|cp|` median `~107–117 cp`). Static `0.65/0.25(T=260)/0.10` loses `-25.8` H2H / `-55.4` vs Official.
4. **Endgame Safety Floor (`ply 55+ = 11%`)**: Keep `~89%` in `ply < 55` while preserving `11%` in `ply 55+` (`>= 1.65M` rows at 15M, `>= 3.3M` at 30M). Over-pruning endgames causes VQ dead-codebook collapse (`-24.6 Elo`), while over-allocating `0–15` + `80–110` via per-ply draw filtering (`E1_15m_gold`) starves midgame `31–54` (`-186.2` @ 50k white-box).
5. **MCTS Value Keeps `0.75 * b24(8-sym) + 0.25 * mcts_400v(td=4)` (`+16 to +37 Elo`)**: Directly tested in `exp_p3b_purevp` vs `exp_p3a_purepol` (experimental decoupled builder; bit-identical 15M boards, AB half, and MCTS policy; only MCTS Value KD alpha `0.75 → 0.0`). Removing 8-sym `b24` from MCTS Value degraded **every** 1,600v Oracle Value metric (`Sp_all -0.0146`, `Sp 13-30 -0.0178`, `Sp 31-45 -0.0250`, `MAE_v +0.0077`) and dropped 50k white-box Elo by **`-36.9`** (`-66.8 → -103.7`, H2H `-15.7`). Selfplay `400v td=4` carries single-symmetry + Dirichlet + `cheapSearchProb` variance that 8-sym `b24` effectively denoises.
6. **Policy Sharpening (`T = 0.65`) Cures Target Flattening (`+22.6 Elo` H2H vs `T = 1.00`)**: Raw 400v MCTS policy has `mean_EntH = 1.16`, whereas 0-visit `b24 evalraw` has `1.62` and their `0.75/0.25` convex mixture inflates target entropy to `1.704` (locking student entropy at `1.88–1.96` vs Official `1.761`). Sharpening targets with `T = 0.65` (`EntH 1.704 → 1.295`, experimental offline policy transform) aligns student `EntH` (`1.743 ≈ 1.761`), `MCTS CE` (`1.690 ≈ 1.683`), `Top-5` (`85.50% ≈ 85.62%`), and `Only-Move Top-1` (`63.77%` vs `64.49%`), while lifting Value (`Sp_all +0.0058`, `MAE_v 0.3034`).
7. **Pure 400v MCTS Policy (`mcts_pol_kd = 0.0`) Beats Official on Midgame/Endgame Policy, With an Opening-Noise Tradeoff**: Because monotonic `T = 0.65` cannot reorder moves where 0v `b24` misranks 400v refutations, `exp_p2b_t065` stayed stuck at `Top-3 = 75.12%`. Dropping MCTS policy KD to `0.0` (`exp_p3a_purepol`, experimental decoupled builder) jumped `Top-3` to **`76.75%`** (beating Official in `13-30`, `31-45`, and `46+`), `Top-5` to **`86.62%`** (`> 85.62%`), `CE` to **`1.6819`** (`< 1.6834`), `Non-Only Top-3` to **`62.93%`** (`> 61.67%`), and `Sp 31-45` to **`0.8267`** (`≈ 0.8279`). However, raw selfplay Dirichlet/temperature noise in `ply 0–12` dropped opening `Top-1` (`52.4% → 49.4%`) and `Only-Move` (`63.8% → 62.2%`), causing early-opening losses (`<=15 ply` loss share `14% → 20%`). *(Implementation note: production `datagen/build_dataset.py` currently exposes only unified `kd_alpha`; decoupled per-head KD and policy temperature knobs are experimental recipes not yet wired into `build_config.yaml`.)*
8. **Data Scaling (`15M → 20M → 28M`) Drives Authoritative White-Box `20+0.2` Clock Strength**: Forensic autopsy of white-box games vs Official proved **61–66% of losses are decided by `ply <= 30`** (peaking in `ply 16–30`). Holding the training recipe fixed (`cosine`, `vpr=2`, `T=0.65`, `ema=0.9999`, `50/50` MCTS+AB), scaling from **`13.5M` unique (`p2b_15M`) → `17.7M` unique (`P7_20M`, pure scale)** gained **`+22.3 Elo`** (`-75.52 → -53.22`), and scaling further to **`22.75M` unique (`P9_28M_hybrid_ab`, scale + `40%` decisive-clean `ab_bal5` blend)** reached **`-39.78 ± 25.26`** (`+13.4` over `P7_20M`, cumulative **`+35.7 Elo`** over `p2b_15M` on 500-game White-Box `20+0.2` Clock, `audit: PASS`).
9. **Unique-Board Diversity & Draw-Rate Guardrails for Fresh AB Data (`P8_bal5` vs `P9_28M_hybrid_ab`)**: Replacing the entire AB half with a narrow-opening balanced-50k AB pool (`P8_bal5_20M`: AB-half unique boards fell `-37.5%` from `9.45M → 5.90M`, AB-half `natural_dup_factor = 1.694×`, overall mixed dataset `20M / 14.80M = 1.351×`, `global.mean_d = 0.395`, AB `five% = 63.6%`) improved `5-12` opening & `13-30` VCT Policy Top-3 past Official, **but dropped `-41` to `-50 Elo` vs `P7_20M` across all 3 tracks** (`-49.00` WB Clock, `-41.45` `200k` WB, `-51.86` Default Clock). Filtering `ab_bal5` to decisive-clean games (`87.7% five / 12.3% draw_score / 0% draw_cap`) and blending **`60%` wide-opening AB + `40%` decisive-clean `ab_bal5`** (`P9_28M_hybrid_ab`, `22.75M` unique boards, overall `1.23×` dup, `global.mean_d = 0.3361`) recovered all losses and set the White-Box `20+0.2` Clock record **`-39.78 ± 25.26 Elo`**. Validation hygiene: inspect raw `.jsonl.gz` AB pools (`global_ab` schema) for opening balance/`five%`, then audit built KataGo `.npz` datasets with `datagen/dataset_profile.py profile --dir <ds> --exact-d4 --contract datagen/contracts/mix9_freestyle_gold.yaml` (`global.mean_d <= 0.340` is a hard `error` gate; `diversity.natural_dup_factor <= 1.50` is a `warn` on the full mix, so also check `manifest.ab.natural_dup_factor` to catch AB-half collapse diluted by the 50/50 mix).
10. **Strict `50:50` MCTS:AB Floor & No Hard-Cut Ply Filters**: Shifting the mix to `67%` MCTS / `33%` AB (`P6_24M`, `24M`) regressed vs `50:50` (`P7_20M`) on midgame tactics. Hard-cutting `ply 12/13` MCTS policy KD (`P4a_phase12`, `P5a_ply13`) degraded real-clock gameplay vs smooth uniform `T=0.65` (`p2b_15M` / `P7_20M` / `P9_28M`).

---

## 2. Audited Single-Variable Experiment Ledgers

### 2.0 Authoritative White-Box `20+0.2` Clock & Multi-Track Leaderboard (2026-12-22 to 2026-12-23)

All rows below are **`500` games (`250` pairs)** on `stc_tune_256.json` (`seed = 20261221`, `verify-games: PASS`, `0` faults) across three tracks:
- **WB `20+0.2` Clock** (Authoritative NNUE strength): Real game clock `20+0.2` with white-box overrides (`PolicyLmrMax=0, RazorMaxDepth=0, FutilityMaxDepth=0, AspirationMinDepth=16, AspirationDeltaBase=200`).
- **`200k` WB Nodes**: Deep fixed-node white-box arena (`200,000` nodes/move, `500` games).
- **Default `20+0.2` Clock**: Unmodified Momoku default search heuristics (reveals Policy-LMR raw-logit & Value-tail coupling gap vs Official).

| Model | Data & Recipe Summary | Unique Boards | WB `20+0.2` Clock (500g, `sha`) | `200k` WB Nodes (500g, `sha`) | Default `20+0.2` Clock (500g, `sha`) | `Top-1` | `Top-3` | `Sp_all` | `Sp 13-30` | `unVQ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OFFICIAL`** | Rapfi `mix9svqfreestyle_bsmix` (`6bc0d1b0ff8e`) | — | `REF` | `REF` | `REF` | `51.94%` | `77.00%` | `0.6864` | `0.6000` | `25,620` |
| **`P9_28M_hybrid_ab`** | **28M** (`14M` MCTS + `14M` `60/40` hybrid AB), `vpr=2, T=0.65, cos` | **`22.75M`** | **`-39.78 ± 25.26`** (`a0932ca7ce`) | `-68.27 ± 25.10` (`87c91567e2`) | `-103.73 ± 22.44`* | `51.12%` | `75.81%` | `0.6810` | `0.5850` | **`5,606`** |
| **`P7_20M`** | **20M** (`10M` MCTS + `10M` old AB), `vpr=2, T=0.65, cos` | `17.70M` | **`-53.22 ± 24.55`** (`ec02765aa0`) | `-78.44 ± 25.42` (`a396ddd315`) | **`-71.16 ± 18.87`** (`933709555c`) | `51.50%` | `75.56%` | `0.6787` | `0.5801` | `6,340` |
| `p2b_15M` | **15M** (`7.5M` MCTS + `7.5M` old AB), `vpr=2, T=0.65, cos` | `13.50M` | `-75.52 ± 25.71` (`4bcb1f06f8`) | **`-54.65 ± 23.30`** (`4a36f9552f`) | `-86.52 ± 21.34` (`75cb91fedf`) | `51.19%` | `75.12%` | `0.6750` | `0.5712` | `7,057` |
| `P8_bal5_20M` | **20M** (`10M` MCTS + `10M` unfiltered `ab_bal5`, AB dup `1.69×`, `meanD=0.395`) | `14.80M` | `-102.22 ± 25.45` (`4e64a6d750`) | `-119.89 ± 25.01` (`d265094273`) | `-123.02 ± 21.06` (`082d4e313f`) | `50.69%` | `75.81%` | `0.6751` | `0.5784` | `5,894` |

*\*Ranking & coupling notes: `P9_28M_hybrid_ab` ranks #1 on the authoritative **White-Box `20+0.2` Clock** track (`-39.78 ± 25.26`, `+13.4` over `P7_20M`, `+35.7` over `p2b_15M`). On fixed-node `200k` WB, `p2b_15M` (`-54.65`) and `P6a_mpol30` (`-60.36 ± 24.21`, `sha=772c59fee0`) scored within 1-sigma CI of `P9_28M` (`-68.27`), illustrating that shallow fixed-node arenas still under-resolve deep clock scaling (`p2b_15M` drops `-20.9` Elo from `200k` nodes to `20+0.2` WB clock while `P9_28M` rises `+28.5` Elo). Under unmodified Momoku default heuristics (`20+0.2`), `P9_28M` drops `-64 Elo` (`-103.73`) due to raw-logit gauge/scale drift (`near_mean = +4.12` vs Official `+2.68`, `gap1_5 = 4.48` vs `3.65`) and Value tail inflation (`cp_p90_abs = 1003` vs `692`, `+45%`).*

### 2.1 Two-Track 50,000-Node White-Box AB Ladder (2026-12-21)

All evaluations below used `eval/model_checkup.py` (Track 1: 1,600-position frozen `1,600v` MCTS Oracle `oracle_bench_1600.jsonl`, `sha256: deaee556e17d`; Track 2: `50,000` nodes/move, `200` games = `100` pairs on `ltc_validate_256.json`, `PolicyLmrMax=0, RazorMaxDepth=0, FutilityMaxDepth=0, AspirationMinDepth=16, AspirationDeltaBase=200`, `verify-games: PASS`, search depth parity `37–40` ply). *(Methodology note: future iterative white-box screening should use `stc_tune_256.json` rather than `ltc_validate_256.json` to keep the held-out LTC book free of candidate-selection bias.)*

| Model | Dataset & Single-Variable Delta | 50k White-Box vs Official | H2H vs Prev (50k, 200g) | `Top-1` | `Top-3` | `Top-5` | `Only-Move` | `MCTS CE` | `EntH` | `Sp_all` | `Sp 13-30` | `Sp 31-45` | `MAE_v` | `unVQ` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`OFFICIAL`** | Rapfi `mix9svqfreestyle_bsmix` (`6bc0d1b0ff8e`) | `REF` | — | `51.94%` | `77.00%` | `85.62%` | `64.49%` | `1.6834` | `1.761` | `0.6864` | **`0.6000`** | `0.8279` | `0.3094` | `25,620` |
| **`exp_p1_vpr2`** | 15M `ds_v9_off_b`, `cosine`, **`vpr: 4 → 2`** | **`-45.4 ± 40.8`** (`43.5%`) | `+15.7 ± 45.8` (vs `abl8`) | `50.88%` | `75.12%` | `84.31%` | `62.94%` | `1.7062` | `1.882` | `0.6692` | `0.5654` | `0.8006` | `0.3065` | `6,781` |
| **`exp_p2b_t065`** | 15M, `cosine`, `vpr=2`, **`pol T: 1.00 → 0.65`** | **`-50.7 ± 46.5`** (`42.8%`) | **`+22.6 ± 41.4`** (vs `p1`) | `51.19%` | `75.12%` | `85.50%` | `63.77%` | `1.6896` | **`1.743`** | `0.6750` | **`0.5712`** | `0.8008` | **`0.3034`** | `7,057` |
| `exp_p3a_purepol` | 15M, `cosine`, `vpr=2`, **`mcts_pol_kd: 0.75 → 0.0`** (AB `T=0.65`) | `-66.8 ± 43.5` (`40.5%`) | `-19.1 ± 42.0` (vs `p2b`) | `50.31%` | **`76.75%`** | **`86.62%`** | `62.22%` | **`1.6819`** | `1.822` | **`0.6786`** | `0.5701` | **`0.8267`** | `0.3060` | `7,185` |
| `v9_30m` | **30M**, old `step`, `vpr=4`, `T=1.0` | `-72.2 ± 45.8` (`39.8%`) | — | `50.75%` | `75.44%` | `84.94%` | —* | `1.6983` | `1.901` | **`0.6864`** | **`0.5898`** | **`0.8287`** | **`0.2980`** | `8,113` |
| `abl8_orig` | 15M `ds_v9_off_b`, **`cosine`**, `vpr=4`, `T=1.0` | `-79.5 ± 44.0` (`38.8%`) | — | `50.25%` | `75.69%` | `84.88%` | `61.90%` | `1.7111` | `1.915` | `0.6693` | `0.5549` | `0.8238` | `0.3094` | **`6,070`** |
| `D1_12m` | 12M uniform draw filter, `step`, `vpr=4` | `-103.7 ± 46.5` (`35.5%`) | — | `48.69%` | `75.25%` | `84.62%` | —* | `1.7275` | `1.947` | `0.6519` | `0.5190` | `0.7910` | `0.3169` | `10,990` |
| `exp_p3b_purevp` | 15M, `cosine`, `vpr=2`, **`mcts_val_kd: 0.75 → 0.0`** | `-103.7 ± 45.9` (`35.5%`) | `-15.7 ± 46.1` (vs `p3a`) | **`52.00%`** | `75.19%` | `85.12%` | **`64.08%`** | **`1.6818`** | `1.777` | `0.6640` | `0.5523` | `0.8017` | `0.3137` | `7,228` |
| `T1_orig15m` | 15M `ds_v9_off_b`, `step`, `vpr=4`, `T=1.0` | `-111.4 ± 48.3` (`34.5%`) | — | `50.56%` | `74.88%` | `84.25%` | —* | `1.7034` | `1.896` | `0.6627` | `0.5582` | `0.8024` | `0.3122` | `11,987` |
| `E2_10m_gold` | 10M Gold contract, `step`, `vpr=4` | `-125.0 ± 47.3` (`32.8%`) | — | `51.38%` | `75.00%` | `84.75%` | —* | `1.7034` | `1.892` | `0.6665` | `0.5451` | `0.7827` | `0.3159` | `12,011` |
| `clean_v2` | 15M unfiltered rebuild, `step`, `vpr=4` | `-132.9 ± 49.5` (`31.8%`) | — | `50.38%` | `74.94%` | `84.38%` | —* | `1.7115` | `1.919` | `0.6656` | `0.5527` | `0.7969` | `0.3127` | `12,917` |
| `E2_10m_nodraw` | 10M **0%-draw** dataset, `step`, `vpr=4` | `-155.5 ± 48.2` (`29.0%`) | — | `51.25%` | `74.81%` | `84.25%` | —* | `1.7265` | `1.962` | `0.6799` | `0.5678` | `0.8037` | `0.3201` | `10,522` |
| `E1_15m_gold` | 15M per-ply draw filter, `step`, `vpr=4` | `-186.2 ± 46.1` (`25.5%`) | — | `51.38%` | `74.94%` | `84.56%` | —* | `1.7082` | `1.875` | `0.6596` | `0.5471` | `0.7873` | `0.3186` | `11,987` |

*(Note: `Only-Move` numbers in rows evaluated via merged PR #28 `eval/model_checkup.py` use the Oracle's `is_only_move` labels when present on all rows, falling back to `top1 >= 0.80` when missing — yielding `OFFICIAL = 64.49%` on `oracle_bench_1600.jsonl` [`only_move_count = 966`]. Rows marked `*` were evaluated under an earlier pre-PR #28 prototype filter and are omitted from that column to avoid mixed-denominator comparisons.)*

### 2.2 `Dataset B` (`v9_official_b_15m`) 9-Factor Real-Clock Ablations (2026-12-19)

Evaluated on Momoku real-clock `20+0.1` (`500` games = `250` pairs, `seed=20261217`, `verify-games: PASS`). Baseline **`v9_official_b_15m`** (`sha256: 887920ae811c`): `15.0M` (`50/50` MCTS+AB, no global hard D4 dedup, `kd_alpha=0.75`, AB `dynamic_value_lambda(T=200)`, `ply 55+ = 11%`), S1 `BS=2048 × 400k, step, ema=0.9999` → S2 `BS=8192 × 40k, step, ema=0.9999, rot=false` — scored **`-66.10 ± 21.93`** vs Official (`40.6%`, `83/240/177`).

| Rank | Ablation | Single Change vs `v9_official_b_15m` | `20+0.1` vs Official (500g) | H2H vs Base (500g) | Base Win Confidence (`1-LOS`) | Verdict |
|---:|---|---|---:|---:|---:|---|
| #1 | `abl7_dsb_ema0999` | `ema_decay: 0.9999 → 0.999` | `-86.52 ± 21.53` | **`-34.86 ± 20.43`** | **>99.95%** | Lock `ema_decay = 0.9999` |
| #2 | `abl6_dsb_static_ab` | AB `dynamic_value_lambda(T=200)` → static `0.65/0.25(T=260)/0.10` | **`-121.46 ± 23.99`** | **`-25.76 ± 21.66`** | **99.0%** | Lock `dynamic_value_lambda(T=200)` |
| #3 | `abl2_dsb_s1bs4096` | S1 `BS=2048 (400k)` → `BS=4096 (200k, lr=0.001414)` | `-96.94 ± 21.35` | **`-21.57 ± 20.90`** | **97.9%** | Lock S1 `BS = 2048` |
| #4 | `abl5_dsb_hardd4` | Re-enable global hard D4 deduplication | `-80.63 ± 21.14` | `-13.90 ± 19.90` | **91.5%** | Never hard-D4 dedup |
| #5 | `abl_s2_rot_true` | S2 `rotation_trick: false → true` | `-82.83 ± 20.82` | `-11.12 ± 18.66` | **87.9%** | Lock S2 `rotation_trick = false` |
| #6 | `abl8_dsb_cosine` | LR schedule `step(×0.9) → cosine` | `-74.06 ± 21.59` | `-3.47 ± 20.63` | 62.9% | Re-evaluated on 50k white-box: **`cosine` wins `+31.9 Elo`** (halves dead VQ codes) |
| #7 | `abl4_dsb_keep85mate` | Re-add `85%` hard mate spike | `-75.52 ± 21.06` | `-0.69 ± 20.45` | 52.7% | Keep uniform soft KD |

**2×2 Data × Training Synergy**: Training clean `Dataset B` under the old short schedule (`BS=4096 110k/28k, ema=0.999, rot=true`) severely underfits (`-100.71`), whereas pairing `Dataset B` with the long `400k/40k` `ema=0.9999` schedule gains **`+34.6 Elo`** (`-100.71 → -66.10`); conversely, applying the long schedule to noisy hard-deduped `exp11` data regresses (`-74.79 → -81.37`) by overfitting label noise.

---

## 3. Retired / Falsified Ideas (Do Not Re-Test)

- **0%-draw datasets (`E2_10m_nodraw`)**: Appears flat at shallow `5k` nodes (`-7 Elo`), but collapses **`-30.5 Elo`** behind `E2_10m_gold` at `50k` nodes (`-155.5` vs `-125.0`), inflates `|cp|` median to `167.5 cp` (`1.57×` Official, causing `-3.41` ply depth loss in default clock mode), and produces the flattest policy (`EntH = 1.962`).
- **Per-ply draw downsampling (`E1_15m_gold`)**: Starves midgame `31–54` (`-186.2` @ 50k white-box, worst `31–45` Policy Top-3).
- **Pure `mcts_val_kd_alpha = 0.0` (`exp_p3b_purevp`)**: Drops `-36.9 Elo` vs Official (`-15.7` H2H vs `p3a`) and regresses every 1,600v Oracle Value band.
- **Global hard D4 deduplication (`abl5_dsb_hardd4`)**: `-13.9` H2H / `-14.5` vs Official.
- **Static AB Value `0.65/0.25(T=260)/0.10` (`abl6_dsb_static_ab`)**: `-25.8` H2H / `-55.4` vs Official.
- **S1 `BS=4096` (`abl2`) / `ema_decay=0.999` (`abl7`) / S2 `rotation_trick=true`**: `-21.6` / `-34.9` / `-11.1` H2H respectively.
- **Hard-D4 3-layer symmetry architecture (`v8` / `v7_all_sym`)**: Regressed `-50.1` (`v8`) and failed held-out LTC (`-1.59 ± 7.54`, `H0_REJECTED`).
- **Counterfactual AB branches (`m_b24 != m_ab`)**: H2H `+2.08 ± 21.52` (noise), `-7.3` vs Official.
- **Global label smoothing (`eps=0.015`)**: Blurs midgame (`-7.2 Elo`).
- **Over-aggressive endgame pruning + dead-node filtering (`ply 55+ < 5%`)**: Triggers VQ dead-codebook collapse (`-24.6 Elo`).
- **Scalar `policy_output_bias` patching alone (`+0.365 → +3.742`)**: `0.0 Elo` change while hurting search depth `-1.82` ply.
- **Manual blind engine overrides (`NNUEValueScale=85`, `PolicyLmrBias=508`, `ValueTailSlope=65`)**: All regressed; calibrate only from measured Track 1 scale/shift ratios after matching Official in Track 2 white-box search.
- **`muon-adamw` without gradient clipping**: `15×` gradient spike at step 13k collapses fake-quantized `Mix9s` feature mapping.

---

## 4. Historical Milestones (`v1 → v8`, Condensed Archive)

Early `v1–v8` experiments (2026-12-13 to 2026-12-16) used legacy `25k`-node / `100 ms` matches and retired scripts, so their Elo numbers are **not** directly comparable to Section 2; they are kept only to preserve architectural lessons:

| Milestone | Key Breakthrough / Lesson Preserved |
|---|---|
| **`v1 → v2`** (`2.3M → 1.5M` MCTS) | Proved `value_td_level: 0` (90% hard `{0,1}` game outcomes) severely handicaps NNUE (`-361 Elo`); switching to `value_td_level: 4` (soft MCTS root WLD) is mandatory. |
| **`v3 → v4`** (`2.8M → 5.9M` MCTS) | Added Swap1 / balanced Gold Superset openings and `Inductor` (`2.9×` speedup); proved scaling pure MCTS `4×` still **plateaus completely on Alpha-Beta midgame Value AUC** (`0.825 → 0.824` vs Official `0.907`). |
| **`v5 → v6`** (`6.5M → 11.6M` MCTS+AB) | Injecting Momoku 50k-node Alpha-Beta selfplay shattered the pure-MCTS plateau (`Midgame AUC 0.824 → 0.878`, `+155 Elo` across `v5+v6`). Also proved `--policy-min-prob 0.005` destroys `#4–#25` tail move ordering. |
| **`v7`** (`12.9M`, 8-sym dense `b24` KD) | Removed `0.005` policy truncation (`pol_sum=30000`, `min_prob=0`) and introduced offline 8-symmetry `b24` teacher labeling (`+81.6 Elo` on Policy alone). |
| **Oracle v2 Rebuild (2026-12-16)** | Discovered `oracle_v1` had `0` draw mass (KataGomo `analysis` puts `drawrate` inside `moveInfos`, not `rootInfo`). Rebuilt frozen `1,600v` Oracle with visit-weighted `drawrate` and `eval/oracle_audit.py`. |
| **`v8` / `v9.1` / `v7_all_sym`** | Hard-D4 3-layer architecture (`v8`) and `v9.1` (`val_kd_alpha=0.10`) were rejected at STC (`H0_REJECTED`; `v9.1` did not advance to LTC). `v7_all_sym` passed STC (`+10.77 ± 8.31`) but failed held-out LTC (`-1.59 ± 7.54`, `H0_REJECTED`), after which the Hard-D4 branch was retired (`0d17403`). |
