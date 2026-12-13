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
- **Solution**: Apply `patches/trainer-vq-kmeans-schema.patch`, which allows the one-time schema promotion when `vq_loss` first appears on a model with VQ modules.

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

---

## 4. Infrastructure & Ops Pitfalls

### 4.1 Windows OpenSSH + WSL2 Quirks
- **Job Object kills `nohup`**: Windows OpenSSH terminates all child processes when an SSH session closes. Use a Windows Scheduled Task (`Register-ScheduledTask` / `Start-ScheduledTask`) or `tmux`/`systemd` inside a persistent WSL session for long-running selfplay jobs.
- **UTF-16 stderr noise & quoting**: `wsl.exe` can emit localized proxy warnings on stderr and `cmd.exe` mangles single quotes. Pass bash scripts as base64 into `wsl ... -- python3 -` with stderr redirected, and stream binary files via `dd of=<dst> bs=65536 status=none`.
- **Windows Update reboots**: Always append logs (`>>`) and never wipe existing `.npz` directories on startup.

### 4.2 Shared Cluster Hygiene (`canhazgpu`)
- Always launch jobs through `gpu run --gpus N --timeout ...` so GPUs are cleanly reserved and automatically released when the time budget ends.
- Check `pkill -f <pattern>` carefully: never put `<pattern>` in the same wrapper script command line or it kills itself; match exact binary paths (`pgrep -x katago`).
