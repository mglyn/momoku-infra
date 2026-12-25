# Engineering Pitfalls & Verified Solutions

Every item below was hit, root-caused, and verified experimentally during FlashKataGomo optimization, Mix9sVQ training, and Momoku evaluation. Obsolete workarounds for retired components (e.g., PyKeOps, 4×4090 DDP, static `T=260` AB blending) have been pruned.

---

## 1. FlashKataGomo CUDA & Quantization Pitfalls

### 1.1 Unclipped SwiGLU Activation Spikes Break NVFP4 & FP8 Attention on `b24c256h8tflrs`
- **Symptom**: Enabling NVFP4 (`dn4` / Block-16 GPTQ-NVFP4 `BWQ1`) or FP8 Attention causes severe policy drift (`Pol KL = 0.014–0.071` for NVFP4, `0.0495` for FP8 Attn) even when weight MSE is reduced 25–30× via Hessian GPTQ.
- **Root cause**: `b24c256h8tflrs` has unclipped SwiGLU activations reaching `max ≈ 224` across channels.
- **Solution**: Use **`INT8` GEMM (`s32` accumulate) + `FP16` Attention**. On SM 12.0, `INT8 s32` MMA peak (`577.2 TOPS`) matches `FP8 f16-acc` while achieving `Top-1 = 100.0%`, `Pol KL = 0.001648`, `Val MeanP = 0.005393`.

### 1.2 SM Wave Alignment Is Worth +50% Throughput
- **Symptom**: Upstream default `nnMaxBatchSize` leaves large SM tail waves idle.
- **Solution**: On RTX 5090 / RTX 5090 D v2 (SM 12.0, 170 SMs), use `microB = 85` (`170 / 2`), `numNNServerThreadsPerModel = 2`, `numGameThreads = 340` (`37,818 pos/s` peak inference, `27,183+ pos/s` steady selfplay at the `575 W` TDP wall).

### 1.3 `#pragma unroll 1` Register-Spill Trap in `gemmGrpResRmsKernel`
- **Symptom**: Forcing `#pragma unroll 1` caused a 256-byte local-memory stack spill and slowed the kernel.
- **Solution**: Keep `#pragma unroll` and let the autotuner select the faster split `128×128` path for `C=256`.

### 1.4 KataGomo `selfplay` Rejects `allowResignation = true` When Recording Full Data
- **Symptom**: `ERROR: game loop thread failed: Recording full data currently incompatible with resignation`.
- **Solution**: Always set **`allowResignation = false`** in selfplay configs that write `.npz` training data.

### 1.5 KataGomo `analysis` JSON Has No `drawrate` in `rootInfo`
- **Symptom**: Reading `r["rootInfo"].get("drawrate", 0.0)` always returns `0.0`, silently zeroing all draw targets.
- **Root cause**: `KataGomo` emits `drawrate` per move inside `moveInfos[i]["drawrate"]`, not in `rootInfo`.
- **Solution**: Compute `root_draw = sum(m["visits"] * m["drawrate"]) / sum(m["visits"])` across `moveInfos`, then derive `W = clip(winrate - 0.5 * draw, 0, 1)` and `L = clip(1 - W - draw, 0, 1)`.

---

## 2. Mix9s / Mix9sVQ Trainer Pitfalls

### 2.1 `value_policy_ratio: 4` Copied from Mix10 Starves Mix9 Policy (`-34 Elo`)
- **Symptom**: Models match Official Mix9sVQ on Value (`Sp_all = 0.6864`) yet lag `-1.5%` to `-2.5%` on Policy `Top-3` / `Only-Move`.
- **Root cause**: Upstream Rapfi `mix9net-*.yaml` configs omit `value_policy_ratio` and default to **`1` (`1:1`, `value_lambda = 1.0, policy_lambda = 1.0`)**. Only `mix10vq-f15.yaml` sets `value_policy_ratio: 4`. Setting `4` on Mix9 gives Value `1.60` vs Policy `0.40` (4:1), letting Value monopolize the shared 64-dim line feature table and 65,536 VQ codebook.
- **Solution**: Lower `value_policy_ratio` toward Mix9's native regime (`4 → 2` alone gained **`+34.1 Elo`** @ 50k white-box on identical 15M data; `1` is the upstream Mix9 default).

### 2.2 `step(2k, ×0.9)` Leaves Stage 2 Un-Annealed (`1.22e-4` Final LR, 2× Dead VQ Codes)
- **Symptom**: Running Stage 2 `40k` steps with `step(2000, ×0.9)` terminates at `LR = 0.001 × 0.9^20 = 1.22e-4` (`12.2%` of initial LR), leaving `~12,000` dead VQ codebook entries and costing **`-32 Elo`** @ 50k white-box vs `cosine`.
- **Solution**: Pass `--lr-scheduler cosine` (`lr_scheduler_type: cosine`), which cools smoothly to the trainer default `eta_min = 1e-5`, cutting dead VQ codes from `11,987 → 6,070` and lifting both midgame Value and Policy.

### 2.3 Stage 2 `rotation_trick: true` at `BS=8192` Loses Elo & Triggers Graph Recompilation
- **Symptom**: Enabling `rotation_trick: true` at `BS=8192` degrades strength (`-11.1` H2H / `-16.7` vs Official) and triggers Inductor `rotate_to` recompilation limits under `FullStepGraph`.
- **Solution**: Lock **`rotation_trick: false`** (straight-through VQ) in Stage 2 (`BS=8192`).

### 2.4 `ema_decay = 0.999` Is Too Short for `400k` `BS=2048` Training (`-35 Elo`)
- **Symptom**: `ema_decay = 0.999` (effective `1k`-step window) leaves noisy late weights on `400k` `BS=2048` runs, losing `-34.9 Elo` H2H vs `0.9999` (`10k`-step window).
- **Solution**: Lock **`ema_decay = 0.9999`** in both Stage 1 and Stage 2.

### 2.5 `configargparse` + PyYAML 1.1 Scientific-Notation String Trap (`eta_min: 1.0e-5`)
- **Symptom**: Putting `lr_scheduler_args: {eta_min: 0.00001}` or `1.0e-5` in YAML triggers `TypeError: unsupported operand type(s) for -: 'float' and 'str'` inside `CosineAnnealingLR.step()`.
- **Root cause**: `configargparse` stringifies `1e-05` without a decimal point, which PyYAML 1.1 parses as `str`.
- **Solution**: Omit `lr_scheduler_args` for `cosine` (trainer default is already Python float `1e-5`), or use values whose `str()` retains a decimal point.

### 2.6 `muon-adamw` Unclipped Gradient Spike on Fake-Quantized `Mix9s`
- **Symptom**: `optim_type: muon-adamw` (`lr=0.002`) suffers a sudden `15×` gradient spike around step 13k that collapses fake-quantized `Mix9s` features (`Loss 0.99 → 1.76`, unrecoverable).
- **Solution**: Use `optim_type: adamw` (`clip_grad_norm=1.0`); if testing `muon-adamw`, explicitly set `clip_gradients: true` and lower `lr`.

### 2.7 Zero-PyKeOps Requirement & Dataset Loader Constraints
- **PyKeOps removed**: The in-repo trainer uses SM80+ CUDA PTX `Flash-VQ` with chunked Triton VQ fallback (zero `pykeops` / `g++` dependency).
- **`gpu_katago_tensor` / `batched_katago_numpy`**: Both require **`num_worker: 0`**. Avoid listing duplicate shard directories/copies in `train_datas` (the default `gpu_katago_tensor` loader iterates listed shards without content-hash deduplication, so duplicates silently alter source mix ratios). For `batched_katago_numpy` on `<64 GiB` RAM hosts, keep `decoded_cache_bytes` + worker overhead `< 0.50 × MemAvailable` (prefer GPU-resident `gpu_katago_tensor` on 24–32 GiB GPUs).
- **VQ `kmeans_init` metric schema transition**: Handled natively in `training/trainer/trainer/base.py` (no external patches).

---

## 3. Data, Target-Label & Evaluation Pitfalls (Highest Elo Impact)

### 3.1 Momoku Search-Parameter Coupling Masks & Distorts NNUE Quality (4-Layer Coupling)
- **Symptom**: Evaluating a newly trained NNUE only under Momoku's default `20+0.2` clock mode can understate true strength by **`-41 Elo`** on identical `momoku@b7e8cc5` (e.g., `P9_raw_28m`: **`-39.78`** in White-Box `20+0.2` Clock vs **`-80.63`** in Default `20+0.2` Clock, `-2.20 ply` depth loss; up to `-64 Elo` on older pre-`b7e8cc5` engines).
- **Root causes (4 verified couplings in `momoku/src/move.cpp` & `src/search.cpp`)**:
  1. **Policy additive gauge shift (`near_mean`)**: `momoku/src/move.cpp` feeds un-centered raw `nnueLogits` directly into `PolicyLmr` (`rPly = clamp(3.42 + r2d - 0.252 * raw_logit)`). Because softmax is shift-invariant, trained weights drift freely (`near_mean = +4.12` vs Official `+2.68`, `+1.44` shift → `-0.36` ply LMR under-reduction).
  2. **Policy multiplicative scale (`gap1_5`)**: Temperature sharpening (`T=0.65`) stretches raw logit spread (`gap1_5 = 4.48` vs Official `3.65`, `1.23×`), which simultaneously alters `PolicyLmrScale` slope **and** suppresses `history/counterMove` relative move-ordering weight by `~23%`.
  3. **Per-position arbitrary offset `c(x)` — why global affine calibration alone fails (`DIAG 1A/1B`)**: Softmax cross-entropy leaves an arbitrary per-board constant `c(x)` unconstrained across positions. Applying `eval/model_checkup.py calibrate` (`z' = 0.8147*z - 0.6767`) on `P9_raw_28m` zeroed all global drift warnings and raised Default `20+0.2` search depth by `+1.97` to `+3.28` ply, **yet** spiked `deep_blunder_to_mate` `5×` (`1 → 5` in `300g` H2H: `-8.11 ± 26.01`, `sha=2fdc0da3ca`) and `2.25×` vs Official (`9 vs 4`). Global affine rescaling over-reduces `PolicyLmr` on positions where `c(x)` is low while failing to fix Value-tail over-pruning.
  4. **Value tail inflation (`cp_p90_abs` / `cp_std` / `cp_max`) — confirmed causal by `P10a_valcap_28m`**: Even when median `|cp|` is near Official (`107–120 cp`), heavy tails (`P9_raw`: `cp_p90 = 1003`, `cp_std = 564`, `cp_max = 3049` vs Official `692 / 434 / 1876`) cause `-2.20 ply` depth deficit vs Official and `-41 Elo` Default Clock penalty. Compressing `P9`'s tail (`P10a`: `cp_std = 400`) closed the depth gap vs Official by `+1.41 ply` (`-2.20 → -0.79 ply`) and gained **`+24.6 Elo`** on Default `20+0.2` Clock (`-80.63 → -56.07`, all-time record) without touching Momoku C++!
- **Solution**: Retire fixed-node arenas (`50k`/`200k`) as playing-strength judges (they ignore tree-shape/NPS differences and inverted `p2b_15M` vs `P7_20M`/`P9_raw_28m`). Always run **Track 1** (`eval/model_checkup.py` 1,600v Oracle + Track 1C 3-Gap slices + `--raw-logit-probe`) as a fast diagnostic X-Ray, and judge real strength exclusively via **Double Real-Clock `20+0.2`** (`500g` White-Box + `500g` Default `--arena-no-whitebox`) on the **exact same pinned `momoku` `git_rev`**. If ever adding per-position Policy normalization to Momoku C++, enforce a two-gate bar: Gate A (non-regression & zero NPS loss on `OFFICIAL`) before Gate B (Default Clock gain on trained weights).

### 3.2 The "Target-Smoothing Loss Mirage" & Value-Cap Over-Compression Trap (`P10a`)
- **Target-smoothing loss mirage**: Mixing smooth 0-visit `b24` targets into sharp search labels slashes training/validation KL loss while hurting real gameplay. **Never** accept or reject a target-label change from internal loss curves.
- **Value-cap over-compression (`P10a_valcap_28m`: `+84.0 Elo` Double-Clock swing)**: Capping `max(W,L) > 0.98` into `(0.98, 0.9912]` (`cp_max ≈ 1,123` vs `OFFICIAL` `p99 = 1,715 / max = 1,876`) cut `unVQ` to `5,880`, lifted all 6 Policy metrics to match or beat `OFFICIAL`, and set the Default Clock record (`-56.07`), **but** crashed White-Box `20+0.2` Clock by **`-59.4 Elo`** (`-39.78 → -99.20`, `sha=d65378bada`) because `1,123 cp` is far below `OFFICIAL`'s ceiling and flattens balanced midgame Value gradients (`bal_lt020 SpV: 0.1395 → 0.1064`, `mid13_30_bal SpV: 0.3521 → 0.2833`, `sharp_055_085 SpV: 0.5550 → 0.4528`).
- **Naive post-hoc mate-tail deletion trap**: Simply dropping `|W-L| > 0.99` rows from an already-built `28M` dataset shrinks it to `~23M` **and** inflates `global.mean_d` from `0.3361 → 0.4087` (recreating `P8_bal5`'s draw-flood regression). Any mate-tail downsampling (`keep=0.20`) must be performed **at `build_dataset.py` assembly time** from raw pools while holding `total_rows`, `50:50`, `ply>=55=11%`, and `global.mean_d <= 0.340` fixed.
- **Solution**: Check **Track 1C 3-Gap balanced slices** (`bal_lt020`, `mid13_30_bal`, `sharp_055_085`) alongside `cp_p99`/`cp_max`, and verify every candidate on **both** White-Box and Default `20+0.2` Clock before promoting. Target caps should stay near `OFFICIAL`'s ceiling (`>0.99 → 0.9985`, `cp_max ≈ 1,750–1,850`), never `1,100 cp`.

### 3.3 Policy Target Flattening (`EntH 1.16 → 1.70`) vs Opening Noise (`ply 0–12`)
- **Symptom**: Blending `0.75 * b24_0v (EntH=1.62) + 0.25 * mcts_400v (EntH=1.16)` creates a convex mixture with **`mean_EntH = 1.704`** (`+0.54` NATs flatter than MCTS), locking every trained Mix9sVQ at `EntH = 1.88–1.96` (vs Official `1.761`).
- **Two distinct levers**:
  - **Temperature sharpening (`T = 0.65`)** fixes entropy (`1.88 → 1.74`), `MCTS CE` (`1.706 → 1.690`), `Top-5` (`84.3% → 85.5%`), `Only-Move` (`62.9% → 63.8%`), and gains `+22.6 Elo` H2H — **but cannot fix move rank order** because $p^{1/T}$ is strictly monotonic (`Top-3` stays flat at `75.12%`).
  - **Pure MCTS Policy (`mcts_pol_kd = 0.0`)** breaks midgame/endgame `Top-3` (`76.75%`), `Top-5` (`86.62%`), and `CE` (`1.6819`) past Official, **but exposes `ply 0–12` opening Dirichlet/temperature noise** (`0–12 Top-1: 52.4% → 49.4%`). *(Decoupled `mcts_pol_kd_alpha`, phase split, and `mcts_pol_early_temp` / `mcts_pol_late_temp` / `ab_policy_temp` are supported directly in `datagen/build_dataset.py` since PR #31; note that discontinuous hard cuts at `ply 12/13` still hurt shared Value and Default Clock.)*

### 3.4 Removing 8-Sym `b24` Value Denoising from MCTS Hurts Both Oracle Value & White-Box Elo
- **Symptom**: Dropping MCTS Value KD alpha from `0.75 → 0.0` (`exp_p3b_purevp` vs `exp_p3a_purepol`, experimental decoupled builder) regressed every Oracle Value band (`Sp_all -0.0146`, `Sp 13-30 -0.0178`, `Sp 31-45 -0.0250`) and lost **`-36.9 Elo`** vs Official (`-15.7` H2H).
- **Root cause**: Selfplay MCTS `td=4` runs 1 symmetry under Dirichlet exploration noise and `cheapSearchProb=0.75`; 8-symmetry `b24` removes rotation/exploration variance.
- **Solution**: Keep MCTS Value KD at `0.75` (do not set MCTS Value KD to `0.0`).

### 3.5 `value_td_level: 0` Throws Away Soft Search Value
- **Symptom**: `raw_npz.py` defaults to `value_td_level = 0` (`90.2%` hard `{0, 1}` game outcomes), yielding `-360.9 Elo` vs Official.
- **Solution**: Always set **`value_td_level: 4`** (`globalTargetsNC[:, 16:19]`).

### 3.6 Global Hard D4 Dedup, 0%-Draw Datasets, and Per-Ply Draw Filtering All Regress
- **Global hard D4 dedup**: Destroys natural opening/joseki frequency priors (`-13.9` H2H / `-14.5` vs Official). Exclude held-out evaluation books across all 8 symmetries, but do **not** deduplicate training rows globally.
- **0%-draw datasets (`E2_10m_nodraw`)**: Looks neutral at `5k` nodes (`-7 Elo`), then collapses **`-30.5 Elo`** at `50k` nodes (`|cp|` median `167.5`, `EntH = 1.962`).
- **Per-ply draw downsampling (`E1_15m_gold`)**: Starves midgame `31–54` (`-186.2` @ 50k white-box).
- **Endgame over-pruning (`ply 55+ < 5%`)**: Triggers VQ dead-codebook collapse (`-24.6 Elo`); keep **`ply 55+ = 11%`**.

### 3.7 `--policy-min-prob 0.005` Collapses Tail Move Ordering (`#4–#25`)
- **Symptom**: Zeroing policy probabilities `< 0.005` starves secondary refutation/defense moves (`-81.6 Elo` lost on Policy alone).
- **Solution**: Keep dense policies (`min_prob = 0.0`) quantized via largest-remainder `int16` summing to `30000` (`3.3e-5` resolution).

### 3.8 Pure MCTS Plateaus on Alpha-Beta Midgames & Static AB `T=260` Regresses `-55 Elo`
- **Symptom**: Pure MCTS selfplay plateaus on Alpha-Beta midgame tactics regardless of scale; conversely, blending AB Value with a fixed static `0.65/0.25(T=260)/0.10` loses `-25.8` H2H / `-55.4` vs Official.
- **Solution**: Maintain a strict **`50%` MCTS + `50%` Momoku 50k-node AB** floor (both `33/67` AB-heavy `P6b_ab67` and `58/42` MCTS-heavy `P5_24M` regressed), using Rapfi-style **`dynamic_value_lambda` + `WinrateModel(T=200, mate=20000)`**.

### 3.9 Narrow-Opening AB Pools & Draw Flood Collapse Strength Even When Policy Top-3 Rises (`-41` to `-52 Elo`)
- **Symptom**: `P8_bal5_20M` (100% `ab_bal5` AB half) lifted `5-12` opening & `13-30` VCT Policy Top-3 above Official and cut unused VQ codes, yet **dropped `-41` to `-52 Elo` vs `P7_20M` across all 3 tracks** (`-49.00` WB Clock: `-102.22` vs `-53.22`; `-41.45` `200k` WB; `-51.86` Default Clock).
- **Root causes**:
  1. **AB-half unique-board starvation**: Narrow balanced 5-ply openings reduced unique AB boards by `-37.5%` (`9.45M → 5.90M`, AB-half `natural_dup_factor = 1.694×`; note that in the 50/50 mixed dataset the aggregate ratio `20M / 14.80M = 1.351×` masks the AB-half collapse below the `1.50` warn threshold).
  2. **Draw flood**: Unfiltered balanced selfplay pushed built-dataset `global.mean_d` from `0.343 → 0.395` (AB `five% 74.4% → 63.6%`), violating the hard gold contract gate `global.mean_d <= 0.340` (`error`).
- **Solution**: Check each stage with its matching schema:
  - **Raw AB `.jsonl.gz` pools**: inspect with `datagen/dataset_profile.py profile --dir <raw_ab>` (`global_ab` schema; verify opening distance buckets, `bd_hist`, and end reasons / `five%`), and run a quick root-score/geometry sample check for root balance (`med|sc[0]|`) and per-game `max_cheb >= 5` coverage before full-scale generation.
  - **Built KataGo `.npz` datasets** (both AB-only subsets and final mixed training sets): validate with `datagen/dataset_profile.py profile --dir <ds> --exact-d4 --contract datagen/contracts/mix9_freestyle_gold.yaml` (`global.mean_d <= 0.340` is a fail-closed `error` gate; `diversity.natural_dup_factor <= 1.50` is a `warn` guardrail) AND inspect `manifest.ab.natural_dup_factor` so AB-half collapse is never diluted by the MCTS half. Filter balanced AB pools to decisive-clean games (`0% draw_cap`) and blend with wide-opening AB (`60/40` hybrid in `P9_28M_hybrid_ab` → `-39.78` WB Clock).

### 3.10 Unverified Opening Generators & Hard-Cut Ply-Boundary Cliffs
- **Opening generator trap**: Never launch large-scale AB selfplay without first auditing a small sample (`~1,000` games) for root balance (`med|sc[0]|`), `max_cheb >= 5` wide-board coverage, and zero malformed moves — a bad UHO/opening generator can produce heavily lopsided or center-trapped pools that waste an entire cloud run.
- **Hard-cut ply-boundary cliff**: Discontinuously switching policy KD alpha at `ply 12/13` (`P4a_phase12`, `P5a_ply13`) degrades real-clock stability compared to smooth, continuous `T=0.65` target sharpening.

### 3.11 Legacy `WB5` Omitted `PolicyPruneMaxDepth=0` (`+57.2 Elo` Mirage) & Unregistered Deprecated AB Pools (`AB-v1/v2`)
- **Legacy `WB5` mirage (`Diag C`)**: `WHITEBOX_UCI_OPTIONS` originally disabled only 5 parameters and left `PolicyPruneMaxDepth=16` active (`z_eff < 11.625 - 0.75 * d` hard `break`). Because `OFFICIAL` has lower raw `z_5 = 7.07` than our `T=0.65` models (`8.34–8.76`), disabling `PolicyLmr` while leaving `PolicyPrune` on selectively crippled `OFFICIAL` (`base bm/dbm = 3/5 → 1/1` once disabled), artificially inflating `P9_raw` by **`+57.2 Elo`** (`WB5 -39.78` vs **True `WB6 -96.94`**, `gsha=e98db07987`). Similarly, per-position `log_softmax + 11.69f` in `MovePicker::extraScore()` failed Gate A on `OFFICIAL` (`-12.39 ± 9.38`, `H0_REJECTED`, `-1.92` ply) because it destroyed `OFFICIAL`'s cross-position `LSE` (`11.70 ± 2.25`) adaptive scheduling across `PolicyPrune` and `PolicyLmr`.
- **Silent re-injection of deprecated AB pools (`AB-v1/v2`)**: Early AB batches `AB-v1a/v1b` (Dec 15 `v1` format missing `bd` exact/bound tags, `bd="?"`) and `AB-v2a/v2b` (Dec 18 weak self-trained `v7.1` `-150..-200 Elo` selfplay at `20k` nodes) were left unregistered and undeleted, and `60.4%` (`8.45M` rows) of them were mixed back into `P9/P10a/P10b/P10c` when compensating for `AB-v3-bal5`'s narrow openings.
- **Solutions (enforced in code)**:
  1. `eval/model_checkup.py` `WHITEBOX_UCI_OPTIONS` now includes **`("PolicyPruneMaxDepth", 0)`** (`WB6`). Never compare legacy `WB5` scores with `WB6`.
  2. All raw pools are now registered in [`datagen/data_registry.yaml`](../datagen/data_registry.yaml) and documented in [`docs/DATA_REGISTRY.md`](DATA_REGISTRY.md). Production dataset builds MUST set `registry_path: datagen/data_registry.yaml`, `allow_deprecated_pools: false`, and `min_ab_record_version: 2` so `build_dataset.py` rejects deprecated pools and `v1` missing-`bd` AB records fail-closed and writes complete `pool_lineage` into `manifest.json`.

### 3.12 KataGomo `PL[W]` 2-Stone Handicap Leakage & High-Draw Legal MCTS Exposure (`MCTS-v3-gold`, `exp14a`)
- **Symptom**: Pre-PR #36 KataGomo MCTS pools (`MCTS-v3-gold`, `MCTS-v5-tight`) contained `15.82%` / `18.46%` (`1,652,644` raw rows) illegal 2-stone Freestyle handicap states (`own - opp not in {0, -1}`, `D = 0.01–0.02`, `|v| = 0.97–0.98`, `mean_ply = 12–14`) because KataGomo ignored `PL[W]` on `AB/AW` startPoses. Filtering them via `mcts_parity_policy: drop_invalid` in `exp14a` cleanly repaired opening and balanced slices (`open_5_12 Top-1: 49.88% → 51.33%`, `bal_lt020 Sp: 0.0885 → 0.1170`), **yet** `exp14a` (`15M`, `12.70M` unique) trailed `P11_clean17m` (`17M`, `14.64M` unique) by `-46.3 Elo` in True `WB6` (`-145.54` vs `-99.20`).
- **Root cause**: Full-pool audit (`10,072,159` rows) showed that once the `15.82%` blowout handicap rows are removed from `MCTS-v3-gold`, its remaining `84.18%` (`6,591,760`) legal rows carry a **`53.86%` draw rate** (`|v| = 0.4220, mean_ply = 40.8`; vs `MCTS-v5-tight` legal `D = 0.4189, |v| = 0.4971, mean_ply = 30.9`). Stacking `-13.2%` fewer unique boards with `ab_draw_keep_prob: 0.35 → 0.62` pushed dataset `mean_d` from `0.2878 → 0.3414` (Oracle `mid13_30_bal D = 0.5068` vs `OFFICIAL 0.4254`) and depressed `ply 13-30` Value (`Sp 13-30: 0.5726 → 0.5439`).
- **Solution**:
  1. Always enforce `mcts_parity_policy: drop_invalid` (or `reject` on newly generated 0-handicap pools) and `mcts_max_ply: 95` / `ab_max_ply: 95`, and run `datagen/validate_pool.py` (including Momoku official cross-check) before every build.
  2. Never pick `ab_draw_keep_prob` blindly — compute it against the **post-parity-filter** MCTS draw rate (targeting `mean_d ≈ 0.29–0.31` when pairing with `MCTS-v3-gold`), and generate fresh 0-handicap MCTS pools with higher tactical decisiveness rather than relying on `MCTS-v3-gold` alone.
  3. Keep `ab_bestmove_policy_weight = 0.10` as the candidate baseline for the next round (`+20.15 Elo` True `WB6` point estimate in `exp14b` vs `exp14a`; confirm via direct H2H / `0.15–0.20` sweep before permanently locking), and do not enable full-strength global `value_direction_lambda = 0.10` (`+39.16 Elo` Default but `-27.63 Elo` True `WB6` in `exp15`).

### 3.13 Non-Orthogonal `policy_lse_loss` Gradient ($\nabla_z \operatorname{LSE}_E(z) = p_E$) & Premature Full-Scale Runs (`distill_15m_off_vp_lse`)
- **Symptom**: Replacing `policy_reg_lambda = 0.001` with `policy_lse_lambda = 0.02` (`distill_15m_off_vp_lse`) eliminated `76%` of per-position raw-logit gauge drift (`std(dLSE): 1.734 → 0.417`, `ply_slope_drift: -2.940 → +0.022`, turning all three `ply[0,50)` Default depth bands positive: `-1.95 / -1.61 / -0.39 → +0.11 / +0.20 / +0.33`, and converging their NPS within `±0.2%`: `+0.2% / +0.2% / -0.2%`), **yet** degraded S2 `p_loss` by `+20%` (`0.0407 → 0.0488`), opening `0-12` KL by `+30%` (`0.061 → 0.079`), Oracle `Top-1 / Only-1` by `-1.00pp / -1.14pp`, `WB6` from `+2.08 → -9.73`, and `Default` remained `-35.56 ± 16.21` (`ply >= 50` depth `-1.12 ply`).
- **Mathematical root cause & mechanism hypothesis**: Confusing shift-invariance of $D_{\text{KL}}(q\Vert p)$ under $z \mapsto z + c\mathbf{1}$ with gradient orthogonality of $\operatorname{LSE}_E(z)$:
  - $\frac{\partial \operatorname{LSE}_E(z)}{\partial z_i} = p_{E,i}$, so $\langle \nabla_z D_{\text{KL}}(q\Vert p), \nabla_z \operatorname{LSE}_E(z) \rangle = \sum_{i\in E} (p_i - q_i) p_{E,i}$ is generally non-zero, and the actual auxiliary MSE gradient $\nabla_z L_{\text{LSE}} = 2\lambda(\operatorname{LSE}_E(z) - t)\,p_E$ concentrates on the `#1` move rather than shifting all cells uniformly (with gradient alignment or conflict depending on the sign of $\operatorname{LSE}_E(z) - t$ and the inner product).
  - On sharp/only-move positions where $p_{E,1} \approx 0.80$, ~80% of the `LSE` update hits $z_1$ rather than applying a uniform shift — a plausible mechanism hypothesis for the observed Policy KL degradation, `late only=T` `top3` inflation (`+0.61`: `6.75 vs 6.14`), and `ply >= 50` depth drop (noting that `policy_reg_lambda = 0.001` was simultaneously disabled, so the run evaluates the regularizer replacement as a whole).
- **Rules**:
  1. **Do NOT use `policy_lse_lambda = 0.02`** (or any heavy `LSE` penalty) as a gauge regularizer. Strict gradient orthogonality $\langle \nabla_z D_{\text{KL}}(q\Vert p), \nabla_z \bar{z}\rangle \equiv 0$ requires BOTH a uniform gradient along $\mathbf{1}$ AND matching normalization support between `KL` and the mean anchor (in the current trainer where `KL` softmax spans all 225 cells while $E$ is empty-only, $\langle \nabla_z D_{\text{KL}}(q\Vert p_{\text{board}}), \nabla_z \bar{z}_E\rangle = -\frac{\sum_{i\in O} p_i}{|E|}$, which is non-zero whenever occupied cells carry residual probability mass) — and even strictly orthogonal logit-space terms must still be checked for shared-trunk (`feature_sum`) interference.
  2. **Always run a short diagnostic smoke check** (verifying `p_loss`, `v_loss`, and ply-banded raw logits show zero KL regression) **before** committing an 85-minute full-scale training run for any new auxiliary loss.

---

## 4. Infrastructure & Ops Pitfalls

### 4.1 Windows OpenSSH + WSL2 Quirks
- **Job Object kills `nohup`**: Windows OpenSSH terminates child processes on session close unless detached properly inside a persistent WSL session or Windows Scheduled Task.
- **CRLF & quoting**: Always strip `\r` (LF line endings) before piping bash scripts to WSL, and pass scripts via files rather than nested `cmd.exe` quotes.
- **WSL `/tmp` persistence**: Keep persistent compiled evaluation binaries and run scripts under `/root/` (not `/tmp/`) so Windows reboots never wipe them.

### 4.2 Shared GPU Hygiene (`canhazgpu`) & Real-Clock Match Isolation
- Always wrap GPU workloads in `gpu run --gpus 1 --timeout <dur> --note <name> -- ...`, and run CPU-only post-training evaluations **outside** `gpu run` so the GPU is released immediately after `.bin.lz4` export.
- **WSL2 WDDM idle VRAM false positive**: On Windows/WSL2 desktop hosts, WDDM can hold `~120–160 MiB` of VRAM when `nvidia-smi` shows zero compute processes, tripping `canhazgpu`'s default `--memory-threshold 100`. Verify `nvidia-smi` reports zero running compute processes, then pass the official `--memory-threshold 512` flag (`gpu run --memory-threshold 512 --gpus 1 ...`).
- **Never run real-clock CPU matches alongside GPU training / `pinned_ram` / Inductor compilation**: Starting a GPU training run while a real-clock `20+0.2` CPU arena was active on the same host (`DIAG 1B`) caused 2 CPU-starvation time forfeits (`audit: FAIL`). Run authoritative real-clock arenas on dedicated, idle CPU nodes.
- **Never mix `momoku` binary `git_rev` across comparisons**: Running a local checkup binary pinned at `f4a3f21` (~150 commits behind `b7e8cc5`, pre-fused AVX2 and pre-clock-TM fixes) distorted `P9_raw` Default Clock by `-23.1 Elo` (`-103.73` vs true `b7e8cc5` `-80.63`) and `P10a` WB Clock by `+23.0 Elo` (`-76.25` vs true `b7e8cc5` `-99.20`). Always inspect and record `report.json["git_rev"]` and keep all compared runs on the exact same commit.
- Never use `pkill -f <pattern>` when `<pattern>` appears in the caller's own command line.

- **Over-aggressive `ab_draw_keep_prob` and `tanh(0.98/0.012)` value capping on clean AB data (`P11` / `P12`, 2026-12-24)**:
  - On clean `AB-v4-wide-50k` (`78.2%` decisive `50k`-node `v2` games), dropping `ab_draw_keep_prob` to `0.35` over-sharpened `mean_d` from `0.3457 → 0.2878` (`|cp|m = 125.0`), pulling Default Clock `-6.8 Elo` below `WB6`; keep `ab_draw_keep_prob` gentle (`~0.75–0.85`, targeting `mean_d ≈ 0.32–0.33`).
  - Applying `P10a`'s `tanh(0.98/0.012)` value tail cap (`P12_clean17m_valcap`, `33.3%` rows capped) regressed **`-32.5 Elo` in True `WB6`** (`-99.20 → -131.74`) and **`-33.0 Elo` in Default** (`-106.01 → -138.99`), degraded `pearson_v` (`-0.010`), and spiked `WB6` `eval_cliff` `7×` (`2 → 14`). Do not apply `0.98` value capping to clean modern `v2` AB data.

### 4.3 Cloud Spot-Instance Concurrency Cap (`<= physical_cores`)
- **Symptom**: Saturating all `64` vCPUs (32 physical Zen 4 cores with AVX-512) triggered repeated spot-instance preemption within 15–57 minutes and degraded SMT NPS stability.
- **Solution**: Cap sustained CPU concurrency at **`<= physical_cores` (`<= vCPU / 2`, e.g., `--workers 32` on 64-vCPU hosts, `--workers 12` on 24-CPU hosts)** and sync output shards periodically.
