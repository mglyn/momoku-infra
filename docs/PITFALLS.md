# Engineering Pitfalls & Verified Solutions

Every item below was hit, root-caused, and verified experimentally during FlashKataGomo optimization and Mix9sVQ training.

---

## 1. FlashKataGomo CUDA / Quantization Pitfalls

### 1.1 Unclipped SwiGLU Activation Spikes Break NVFP4 & FP8 Attention on `b24c256h8tflrs`
- **Symptom**: Enabling NVFP4 (`dn4` / Block-16 GPTQ-NVFP4 `BWQ1`) or FP8 Attention on `katagomo_b24c256h8tflrs.bin.gz` causes severe policy drift (`Pol KL = 0.014–0.071` for NVFP4, `0.0495` for FP8 Attn) even when weight MSE is reduced 25–30× via Hessian GPTQ.
- **Root cause**: `b24c256h8tflrs` has unclipped SwiGLU activations reaching `max ≈ 224` across channels. 4-bit activation quantization clips/distorts the tail; FP8 E4M3 attention loses precision on sharp logits.
- **Solution**: Use **`INT8` GEMM (`s32` accumulate) + `FP16` Attention**. On SM 12.0 (RTX 5090D v2), `INT8 s32` MMA peak (`577.2 TOPS`) equals `FP8 f16-acc`, while achieving **`Top-1 = 100.0%`, `Pol KL = 0.001648`, `Val MeanP = 0.005393`** (2.5× lower KL than upstream default `perf_int8_mx8`).

### 1.2 SM Wave Alignment Is Worth +50% Throughput
- **Symptom**: Upstream default `nnMaxBatchSize` leaves large SM tail waves under-utilized.
- **Root cause**: `FASTCUDA` schedules one or two CTAs per position-group across SMs; misaligned batch sizes waste the last wave.
- **Solution**:
  - **RTX 5090D v2 (170 SMs)**: `microB = 85` (`170 / 2`), `numNNServerThreadsPerModel = 2`, `numGameThreads = 340`. Pure inference reaches **`37,818 pos/s`** (+51.5% over upstream default `24,962`); steady selfplay hits the `575 W` TDP wall at **`27,183+ pos/s`** (`avgB = 82.3/85`).
  - **2× A100 80GB PCIe (108 SMs/card)**: `microB = 54` (`108 / 2`), `numNNServerThreadsPerModel = 4` (2 streams/GPU), `numGameThreads = 432`. Hits `300 W/card` TDP wall at **`21,089–23,399 pos/s`** (`1.92×` dual-GPU scaling, `avgB = 53.99/54`).

### 1.3 Porting `FASTCUDA` to A100 (SM 8.0)
- **Symptom**: Compile error on `sm_80` due to FP8 MMA PTX instruction `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`.
- **Solution**: Guard `mma_fp8_f16_16832` with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890` and compile with `-gencode=arch=compute_80,code=sm_80`. The `INT8` (`s8/s32`) path runs natively on SM 8.0 Tensor Cores.

### 1.4 `#pragma unroll 1` Register-Spill Trap in `gemmGrpResRmsKernel`
- **Symptom**: Forcing `#pragma unroll 1` to cut register pressure caused a 256-byte local-memory stack frame spill and slowed down the kernel.
- **Solution**: Keep `#pragma unroll` and let the autotuner select the faster split `128×128` path for `C=256`.

---

## 2. `pytorch-nnue-trainer` Pitfalls

### 2.1 PyKeOps Link Failure: `/usr/bin/ld: cannot find -lnvrtc`
- **Symptom**: `model/vq.py` unconditionally imports `pykeops.torch.LazyTensor`. Without `LIBRARY_PATH`, PyKeOps prints `/usr/bin/ld: cannot find -lnvrtc` when compiling its CUDA JIT engine.
- **Root cause**: `LD_LIBRARY_PATH` only affects the runtime loader, not `ld` during KeOps C++ compilation.
- **Solution**: Export **`LIBRARY_PATH="$CUDA_HOME/lib64"`** alongside `LD_LIBRARY_PATH`, and clear `~/.cache/keops*` if a broken cache was previously written.

### 2.2 `batched_katago_numpy` Rejects `num_worker > 0`
- **Symptom**: `ValueError: data_pipeline requires num_worker=0`.
- **Solution**: Always set `num_worker: 0` and `data_pipeline: {}` when using `dataset_type: batched_katago_numpy`. The dataset spawns its own internal C++ packed decode worker pool (e.g., 12 workers, queue=96).

### 2.3 Upstream Bug: `metric schema changed` on Iteration 4 with VQ `kmeans_init: true`
- **Symptom**: Stage 2 `Mix9sVQ` (`codebook_size: 65536, kmeans_init: true`) crashes on iteration 4 with:
  `RuntimeError: Training step validation failed: iteration 4 ... metric schema changed from [..., value_loss] to [..., value_loss, vq_loss, vq_cluster_size_q01, ...]`.
- **Root cause**:
  - Iterations 0–3 buffer features until `65,536` samples are accumulated; `vq.forward` returns `(x, None)` (no `vq_loss` / `vq_*` aux metrics).
  - At the end of iteration 3, `_accumulate_input_batch` triggers `_init_embed` and sets `inited = True`, **but iteration 3 still returns the pre-init schema**.
  - On iteration 4, `vq.forward` emits `vq_loss` and `vq_*` metrics for the first time, tripping `_synchronize_step_validity`.
- **Solution** — The [Mix9 adapter](../training/models/mix9/README.md) installs `patches/trainer-vq-metrics.patch` for the transition after codebook initialization. The hard-D4 patch has a separate implementation for the archived v8 experiment. Do not stack the two patches.

### 2.4 Stage 2 VQ Under-Training & `rotation_trick` + `kmeans_sample_multiplier`
- **Symptom**: Running Stage 2 for only 6,000 steps with `rotation_trick: false` and `kmeans_sample_multiplier: 1` left `mapping 1/2` with 14%–24% unused codebook entries (`9,401` / `15,855` dead codes in v2).
- **Solution**: Enable **`rotation_trick: true`** and **`kmeans_sample_multiplier: 4`** with `lr_scheduler_type: cosine` and ≥10,000 steps @ BS=2048. In v3 this raised active codebook utilization to **`96.2%` (`mapping 1`, only 2,508 unused) / `90.1%` (`mapping 2`, 6,489 unused)** with **zero Stage 1 → Stage 2 validation policy loss degradation** (`1.3503 → 1.3442`).

### 2.5 `--dynamo_backend no` Costs 2.9× Training Speed on RTX 5090D v2
- **Symptom**: Passing `--dynamo_backend no` kept 5090D v2 at 60–64% GPU utilization (`9,470 samples/s` on Stage 1 `Mix9s`—half the throughput of an RTX 4080 SUPER!).
- **Solution**: Use **`--dynamo_backend inductor --dynamo_mode max-autotune`** for Stage 1 (`BS=2048`) and **`--dynamo_backend inductor --dynamo_mode default`** for Stage 2 (`BS=2048`). Measured on 5090D v2: Stage 1 jumped **`9,470 → 27,790 samples/s` (`2.93×`, 99% GPU util)** and Stage 2 jumped **`6,900 → 13,900–17,200 samples/s` (`2.0–2.5×`)**.

### 2.6 `configargparse` + PyYAML 1.1 Scientific-Notation String Trap (`eta_min: 1.0e-5`)
- **Symptom**: Putting `lr_scheduler_args: {eta_min: 0.00001}` or `1.0e-5` in YAML triggers `TypeError: unsupported operand type(s) for -: 'float' and 'str'` inside `CosineAnnealingLR.step()`.
- **Root cause**: `configargparse` parses `0.00001` to Python float `1e-05`, re-serializes the dict with `str(1e-05) == "1e-05"` (no decimal point), and `type=yaml.safe_load` (PyYAML 1.1) parses `"1e-05"` without a decimal point as a `str`.
- **Solution**: Omit `lr_scheduler_args` for `cosine` (the trainer default is already Python float `1e-5`), or use values whose `str()` keeps a decimal point (e.g., `0.0001`).

### 2.7 `muon-adamw` Unclipped Gradient Spike on Fake-Quantized `Mix9s`
- **Symptom**: Training `Mix9s` with `optim_type: muon-adamw` (`lr=0.002`) converged ~3× faster initially (`Val@10k = 0.9572`), then suffered a sudden `15×` gradient norm spike (`0.94 → 13.87`) at iteration 13,000 that collapsed the feature mapping (`Loss 0.99 → 1.76`, never recovered).
- **Root cause**: `utils/training_utils.py` defaults `muon_args.clip_gradients = False`, and Muon's orthogonalized step size is much larger than AdamW at `lr=0.002` against `Mix9s`'s clamped fake-quantization boundaries.
- **Solution**: Use `optim_type: adamw` (`lr=0.002`, `cosine`, `clip_grad_norm=1.0`) for rock-solid zero-spike convergence (or if experimenting with `muon-adamw`, explicitly enable `clip_gradients: true` and lower `lr`).

### 2.8 `batched_katago_numpy` Rejects Duplicate `file_sha256` Across `train_datas`
- **Symptom**: Attempting to oversample an AB shard folder by symlinking/hardlinking a second directory (`tdata_ab_x2`) crashes `batched_katago_numpy` dataset planning on duplicate `file_sha256`.
- **Solution**: Never duplicate `.npz` files via links/copies to change mix weights. Instead scale the underlying unique data (or split/balance shard counts naturally) so every shard has a unique SHA256.

### 2.9 4-GPU DDP `Inductor max-autotune` Cache Race & `decoded_cache_bytes` Thrashing (`4.28×` Fix!)
- **Symptom 1**: Running `accelerate launch --num_processes 4 --dynamo_backend inductor --dynamo_mode max-autotune` on PyTorch 2.13 caused ranks 2–3 to crash on iteration 1 with `RuntimeError: Cannot access data pointer of Tensor (e.g. FakeTensor)` due to concurrent `/tmp/torchinductor_root` autotune cache races.
- **Symptom 2**: With `data_pipeline: {}` (default adaptive mode) on a 384 GiB RAM 4×4090 host, `decoded_cache_bytes` started at `1.34 GB` and thrashed **`1,055` shard reloads** per 1,000 iterations (`data_wait = 21%`), throttling 4×4090 down to **`15.4k samples/s`** (slower than 1× 5090D v2!).
- **Solution**:
  1. Use `--dynamo_backend inductor --dynamo_mode default` for 4-GPU DDP (zero race, ~30s compile).
  2. Pin the entire decoded dataset in host RAM via `data_pipeline: {host_memory_budget: 240GiB, data_cpu_budget: 48, adaptation: manual, advanced: {decoded_cache_bytes: 160GiB, decode_workers: 48, decode_chunk_batches: 8, ready_queue_batches: 128, pin_memory: true}}`. Result: `cache_reloads_max = 0`, `data_wait = 1.97%`, throughput jumped **`15.4k → 67.3k samples/s` (`4.28×`)**!

### 2.10 `batch_size` in `pytorch-nnue-trainer` Is Global (Divided Across DDP Ranks)
- **Symptom**: Setting `batch_size: 1024` in a 4×4090 DDP YAML left GPUs at only `45–60%` utilization (`~2.4 GB` VRAM, `165 W`) and ran only `32k samples/s` (`256/GPU`) instead of `65k+ samples/s` (`1024/GPU`).
- **Root cause**: `trainer/base.py:298` explicitly defines `batch_size` as the **global** batch size split across processes.
- **Solution**: Always set `batch_size: 4096` for 4-GPU DDP (`1024` per GPU). Also note `Mix9s` is GDDR6X memory-bandwidth bound (`86–91%` mem-BW at `2700+ MHz`), so RTX 4090 power naturally plateaus around `~280–295 W` (not `450 W` TDP) at full `~65–67k samples/s` throughput.

### 2.11 Eliminating `pykeops` / `g++` Dependency in `model/vq.py` (`kmeans` & `export.py`)
- **Symptom**: On minimal cloud containers without `g++` (or slow apt mirrors), `Stage 2` `mix9svq` crashes on iteration 2 (`kmeans_init`) and `export.py` crashes in `_search_codebook` with `OSError: .../keops2.3/.../nvrtc_jit.so: cannot open shared object file`.
- **Root cause**: All training steps use Triton `accelerated_l2_argmin` (`dim=32`), but `kmeans()` and CPU-side `export.py` fall back to `pykeops.torch.LazyTensor`.
- **Solution**: Replace the `LazyTensor` argmin in `kmeans()` and non-stochastic `_search_codebook()` with a 12-line GPU-chunked `torch.matmul` squared-L2/cosine argmin (`chunk_size = 4096`, `||y||^2 - 2 x @ y.T`). Verified `100%` bit-identical to `torch.cdist`, runs in `<0.1s` per K-Means iter, exports in `~30s`, and removes all `g++` / `pykeops` runtime dependencies.

### 2.12 `PipelineCapacityError` on Hosts with `<64 GiB` RAM
- **Symptom**: Setting `decoded_cache_bytes: 28GiB` on a `47 GiB` WSL2 host fails `_setup_data()` with `PipelineCapacityError: required=36.1GB > budget=22.2GB`.
- **Root cause**: The trainer caps per-rank host budget at `~0.55 × MemAvailable` and adds `~5–6 GB` of worker/queue/shuffle overhead on top of `decoded_cache_bytes`.
- **Solution**: Size `decoded_cache_bytes` plus worker/queue overhead below `0.50 × MemAvailable` (e.g., `15GiB` with `decode_workers: 8, ready_queue_batches: 32` on a `47 GiB` single-GPU box).

---

## 3. Data & Target Label Pitfalls (Highest Elo Impact!)

### 3.1 `value_td_level: 0` Throws Away 400-Visit MCTS Soft Value!
- **Symptom**: First self-trained `Mix9sVQ v1` (2.30M rows) scored `-360.9 Elo` vs official Rapfi `Mix9sVQ` (`-141.2 Elo` on value alone with `NNUEPolicyWeight=0`) and had noticeably conservative/flat evaluations (`mean |score| = 167 cp` vs official `244 cp`).
- **Root cause**: `dataset/raw_npz.py` defaults to `value_td_level = 0`, which reads `globalTargetsNC[:, 0:3]` (`nowFactor = 0.0` in KataGomo's `fillValueTDTargets`). In our dataset audit, **90.2% of `td_level=0` targets are hard binary `{0, 1}` single-game outcomes**.
- Meanwhile, **`globalTargetsNC[:, 12:15]` (`value_td_level = 3`, short TD, half-life ~3 plies)** and **`globalTargetsNC[:, 16:19]` (`value_td_level = 4`, pure 400-visit MCTS root value)** are ALREADY stored inside every `.npz` file with only **2.0% hard 0/1 entries**!
- **Solution**: Never train NNUE purely on `value_td_level: 0`. Use `value_td_level: 3` or `4` (or a clean MCTS/outcome blend, e.g., `0.75 * MCTS_root + 0.25 * game_outcome`), and eventually use Knowledge Distillation (`kd_alpha: 0.8`) as in Rapfi's official recipe.

### 3.2 Early-Draw & Komi-Varying Bias Floods Freestyle 15×15 Data with Draws
- **Symptom**: Our initial 2.34M-row Freestyle 15×15 selfplay dataset had **`W = 23.0%, L = 18.0%, D = 58.9%`** (only 37.1% decisive outcomes) and only **7.3%** positions in `5–9 ply`.
- **Root cause**: `allowEarlyDraw = true`, `earlyDrawProbSelfplay = 0.9`, `drawRandRadius = 0.5`, `fancyKomiVarying = true`, and `compensateAfterPolicyInitProb = 0.2` steered Freestyle games into balanced drawn midgames instead of sharp tactical fights.
- **Solution**: Tune selfplay config (`drawRandRadius = 0.0`, `fancyKomiVarying = false`, lower `earlyDrawProbSelfplay`, higher `earlyForkGameProb` & `sidePositionProb`) AND apply offline draw rebalancing + D4 deduplication in `clean_npz.py`.

### 3.3 Policy Noise Tail & Search-Parameter Overfitting to Official Mix9
- **Symptom**: On our 2×2 ablation, turning on Policy gave `+282.9 Elo` for `v1` vs `+378.7 Elo` for official `Mix9sVQ`, and all 5 `blunder_to_mate` by `v1` occurred on sharp 5–8 ply `opengen` openings.
- **Root causes**:
  1. `policyTargetsNCMove[:, 0, :]` contains MCTS visit counts under 25% Dirichlet noise and `rootPolicyTemperature = 1.1`, leaving a noisy 1–2 visit tail.
  2. Momoku's `PolicyLmrBias=486 / PolicyLmrScale=252 / PolicyLmrMax=500` and `NNUEValueScale` are SPSA-fitted specifically to official `Mix9sVQ`'s logit distribution.
- **Solution**:
  1. Prune low-visit policy noise tails and test mild sharpening (`T ∈ {0.85, 1.0}`) in `clean_npz.py`.
  2. Always evaluate new weights on **L1 search-independent Oracle benchmark (`eval/nnue_bench.py`)** before judging by Momoku's frozen `Mix9` search parameters.

### 3.4 KataGomo `selfplay` Rejects `allowResignation = true` When Recording Full Data
- **Symptom**: `ERROR: game loop thread failed: Recording full data currently incompatible with resignation`.
- **Solution**: Always set **`allowResignation = false`** in selfplay configs that write `.npz` training data (even when tuning early-draw settings).

### 3.5 Cross-Paradigm Distribution Shift (Pure MCTS Data Plateaus on Alpha-Beta Midgames)
- **Symptom**: Scaling pure KataGomo MCTS data **4×** (`v2` 1.51M → `v3` 2.83M → `v4` 5.86M) improved opening policy and Elo, yet **left real Momoku Alpha-Beta midgame Value AUC completely flat (`0.825 → 0.818 → 0.824` vs Official `0.907`)**—even though `v4` ALREADY matched Official on held-out KataGomo MCTS midgame (`WDL_KL 0.2520 vs 0.2524`).
- **Root cause**: MCTS selfplay stays on balanced, globally-evaluated trajectories, whereas Alpha-Beta search explores sharp tactical midgames (`ply 15–39`) with asymmetric forcing threats that rarely appear in pure MCTS games.
- **Solution**: Inject Momoku Alpha-Beta selfplay positions (`datagen/momoku_ab_datagen.py`, `50k` nodes/move, `10%` top-K policy perturbation) relabeled by KataGomo (`datagen/relabel_ab_to_npz.py`). Adding just `14.9%` (`972k`) AB data in `v5` shattered the plateau in one shot (`Midgame AUC 0.824 → 0.864`, `Overall AUC 0.875 → 0.906`, `+60.3 Elo`).

### 3.6 AB Relabel Calibration (`Slope` Overshoot & `100v` Policy Noise)
- **Symptom**: `v5` (`100v` relabel, `T_cp=200`, `0.55 MCTS + 0.35 AB + 0.10 outcome`, pure MCTS visit policy) overshot Value calibration `Slope` (`31.8 → 44.3` vs Official `39.4`) and dipped Policy `Top-1` (`50.6% → 48.6%`) even while improving `Pol_KL` (`1.029 → 1.003`).
- **Root cause**: 50k-node AB search amplifies leaf centipawn evaluations relative to single-ply NNUE `200 * ln(r/(1-r))`, making `T_cp=200` with `0.35` AB weight overly sharp; meanwhile `100v` MCTS visit counts add sampling variance on flat/multi-move positions.
- **Solution (`v6`)**: Raise relabel visits to **`128v`**, soften AB cp temperature to **`T_cp=260.0`** with **`0.65 MCTS + 0.25 AB + 0.10 outcome`**, and use **adaptive policy fusion** (`0.80 MCTS + 0.20 raw_NN` when `top1_mcts < 0.85`, pure `100% MCTS` on clear forced moves) with `policy_temp=0.88`.

### 3.7 KataGomo `analysis` JSON Has No `drawrate` in `rootInfo`
- **Symptom**: Reading `r["rootInfo"].get("drawrate", 0.0)` from KataGomo `analysis` mode always returns `0.0`, silently corrupting W/L/D decomposition.
- **Root cause**: In `KataGomo/cpp/search/searchresults.cpp`, `rootInfo` only outputs `winrate` (`W + 0.5*D`); `drawrate` is emitted per-move inside `moveInfos[i]["drawrate"]`.
- **Solution**: Compute `root_draw = sum(m["visits"] * m["drawrate"]) / sum(m["visits"])` across `moveInfos`, then derive `W = clip(winrate - 0.5 * draw, 0, 1)` and `L = clip(1 - W - draw, 0, 1)`.

### 3.8 `--policy-min-prob 0.005` Collapses Tail Move Ordering (`#4–#25`) & Raw Policy Bias Drift
- **Symptom**: In `v6` (`11.57M` rows), `v6` tied Official on Value-Only (`-21.7 ± 60.3 Elo`) and beat Official on Midgame `Pol_KL` (`0.945 vs 0.958`) and all Endgame metrics, yet lost **`-130.7 Elo` (`-0.26 ply`)** as soon as NNUE Policy Ordering turned on (`PolicyLmrMax=0`) and **`-141.7 Elo` (`-0.46 ply`)** with full Policy-LMR.
- **Root causes**:
  1. Pruning policy targets below `0.005` zeroed out moves `#10–#225`, starving the policy head of rank-ordering gradients on secondary refutation/defense moves (`Midgame RawTail(4-10)@15 = 64.7% vs 66.2%`, `Opening Raw24_KL = 0.757 vs 0.667`).
  2. Direct `.bin.lz4` weight inspection showed `Official policy_output_bias = +3.742` vs `v6 +0.910`, shifting Momoku's unnormalized `Policy-LMR` baseline.
  3. Direct single-orientation `128v/400v` supervision left `v6` with **2× higher D4 symmetry jitter** (`19.1 cp` vs Official `9.6 cp`).
- **Solution (`v7`)**: Use **decoupled offline 8-symmetry dense `b24c256h8tflrs` teacher inference** (`min_prob = 0`, `sum = 30000` `int16` precision = `3.3e-5`), stored separately from raw search labels for 30-second CPU re-blending across any `kd_alpha`.
- **Causal Verification in `v7`**:
  1. Zero-truncation 8-sym Policy KD (`pol_kd_alpha = 0.70`) delivered **`+81.6 Elo` on Policy alone**, cutting the Policy gap vs Official by **3×** (`-120.0 → -38.4 Elo`)!
  2. Patching ONLY the scalar `policy_output_bias` (`+0.365 → +3.742`) produced **`0.0 Elo`** (`-127.6` vs `-127.6` on the exact same 64 pairs, while dropping depth `-1.82 ply`), **cleanly falsifying** the scalar bias-offset hypothesis (the remaining `-38 Elo` Policy gap is distribution flatness `pol_H = 1.919 vs Official 1.761`, not scalar bias).

### 3.9 Asymmetric Teacher Distillation Trap: 0-Search `b24c256` Helps Policy (`+81.6 Elo`) But Hurts Value (`-61.3 Elo`) at `val_kd_alpha = 0.60`
- **Symptom**: While `v7` Policy jumped `+81.6 Elo` over `v6`, `v7` Value-Only (`NNUEPolicyWeight=0`) regressed **`-61.3 Elo`** (`-21.7 → -83.0 Elo`), masking most of the Policy gain (`-141.7 → -121.4 Elo` overall).
- **Root cause**: A 0-search `b24c256` forward pass is near-optimal for dense 225-square Policy (`RawKL = 0.00038`), **but cannot see 6–14 ply non-VCF midgame tactics** already solved by `400v MCTS + depth-14 AB`. Setting `val_kd_alpha = 0.60` overwrote 60% of deep-search Value with 0-search raw Value, lowering `Midgame Edge` sign accuracy (`68.4% → 65.0%`) and inflating predicted draw probability (`mean_D 0.290 → 0.316` vs Official `0.271`; Opening `0.344 vs 0.262`).
- **Solution (`v8`)**: Always use **asymmetric KD weights** when distilling from a 0-search teacher: strong Policy KD (`pol_kd_alpha = 0.70` + mild `pol_temp = 0.90`, zero truncation) paired with **search-dominant Value** (`val_kd_alpha = 0.10`, `mate_val_kd_alpha = 0.0`).

### 3.10 Deep-Endgame Training Bloat (`ply 56+`) vs Real Match Decisive-Ply Distribution
- **Symptom**: `v6` and `v7` repeatedly beat Official `Mix9sVQ` on every Endgame (`ply 46+`) L1 metric yet still lost `-121` to `-142 Elo` in real matches.
- **Root cause**: Forensic analysis of `match_v6_vs_official_25k` (`256` games) proved **`78.5%` of losses (`113/144`) are irreversibly decided (`>=300 cp`) by `ply 45`** (`80.8%` of net losses occur in `ply 13–45`), whereas **`23.2%` (`3.00M` rows) of our `12.9M` training mix was `ply 46+`** (`13.2%` = `1.71M` rows in `ply 56–225`, with `mcts_v5` at `20.4%` in `ply 56+`). Memorizing late endgames steals precious `Mix9sVQ` codebook/trunk capacity from `ply 5–45`.
- **Solution (`v8`)**: Downsample late endgames during CPU blending (`ply 0–50`: `100%`, `ply 51–80`: `35%`, `ply 81+`: `15%`), simultaneously removing excess MCTS draw inflation and raising AB tactical share to `43%+`.

---

## 4. Infrastructure & Ops Pitfalls

### 4.1 Windows OpenSSH + WSL2 Quirks
- **Job Object kills `nohup`**: Windows OpenSSH terminates all child processes when an SSH session closes. Use a Windows Scheduled Task (`Register-ScheduledTask` / `Start-ScheduledTask`) or `tmux`/`systemd` inside a persistent WSL session for long-running selfplay jobs.
- **UTF-16 stderr noise & quoting**: `wsl.exe` can emit localized proxy warnings on stderr and `cmd.exe` mangles single quotes. Pass bash scripts as base64 into `wsl ... -- python3 -` with stderr redirected, and stream binary files via `dd of=<dst> bs=65536 status=none`.
- **Windows Update reboots**: Always append logs (`>>`) and never wipe existing `.npz` directories on startup.

### 4.2 Shared Cluster Hygiene (`canhazgpu`)
- Always launch jobs through `gpu run --gpus N --timeout ...` so GPUs are cleanly reserved and automatically released when the time budget ends.
- Check `pkill -f <pattern>` carefully: never put `<pattern>` in the same wrapper script command line or it kills itself; match exact binary paths (`pgrep -x katago`).

### 4.3 Cloud Spot-Instance Reclaim Pattern on 64-vCPU (32 Physical Core) EPYC Hosts
- **Symptom**: Running `62` Momoku AB workers (`97–100%` vCPU saturation across 32 physical Zen 4 cores with AVX-512) caused 4 consecutive Aliyun spot instances to be reclaimed within 15–57 minutes.
- **Solution**: Cap workers at **1 per physical core (`--workers 32`, `~50%` vCPU load)**, which eliminates SMT AVX-512 execution-port contention, retains ~85–90% of game throughput (`1.63M plies/h`, `31.6k games/h`), and ran `3h 05m` nonstop to `5,008,299` plies with `0` errors—paired with a 20-minute incremental shard sync cron for spot resilience.
