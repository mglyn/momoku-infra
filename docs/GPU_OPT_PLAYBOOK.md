# RTX 5090 / 5090 D v2 NNUE Training Optimization Playbook

Engineering lessons distilled from profiling and optimizing `Mix9s` / `Mix9sVQ` on NVIDIA Blackwell (SM120: RTX 5090 32 GiB & RTX 5090 D v2 24 GiB). Intended as a reusable checklist for `Mix10VQ` and future custom board-game NNUE architectures.

---

## 1. Golden Rule: Never Guess from `nvidia-smi` — Always Trace with `nsys`

`nvidia-smi` GPU utilization only reports whether *some* kernel was active inside a coarse sampling window; a GPU running 5 µs kernels separated by 15 µs CPU launch gaps can look busy or fluctuate wildly while burning **82% of wall time in bubbles**.

Always capture a short steady-state Nsight Systems trace:

```bash
nsys profile --trace=cuda,nvtx --cuda-graph-trace=node --force-overwrite=true \
  -o /tmp/nsys_probe/run \
  accelerate launch --mixed_precision bf16 --num_processes 1 --num_machines 1 \
  --dynamo_backend inductor --dynamo_mode reduce-overhead \
  train.py -c config.yaml
nsys export --type=sqlite --force-overwrite=true -o /tmp/nsys_probe/run.sqlite /tmp/nsys_probe/run.nsys-rep
```

Measure four exact numbers from `CUPTI_ACTIVITY_KIND_KERNEL` and `CUPTI_ACTIVITY_KIND_RUNTIME`:
1. **Merged GPU Active %** (union of kernel intervals divided by wall span — never sum overlapping durations).
2. **`cuLaunchKernel` & `cudaLaunchKernel` per step** vs **`cudaGraphLaunch` per step**.
3. **Gap histogram** (`>= 0.5 ms` sync/Python stalls vs `50–500 µs` eager launch bubbles).
4. **Per-stream breakdown** (`streamId` + HtoD/DtoD/DtoH bytes).

---

## 2. How to Read Perfetto Traces Correctly

* **Long `cudaStreamSynchronize` (~10–12 ms) is GOOD when GPU is solid above it**:
  * In `LineTable`, `torch.unique(..., return_inverse=True)` must read the unique count back to host.
  * When CPU is launch-bound (eager), the GPU queue is empty so `cudaStreamSynchronize` shows `0.01 ms` (bad — GPU is starved!).
  * Once ~89% of kernels run inside CUDA Graphs, CPU runs ~11 ms ahead of the GPU and queues the full step in microseconds; CPU waits in `cudaStreamSynchronize` while `streamId=7` executes at **90.8% Active**.
* **Two alternating CPU threads are normal**:
  * Python main thread (`Forward` + `clip_grad_norm` + `MultiTensorAdamW` + `EMA` enqueue) strictly alternates with PyTorch's C++ Autograd engine thread (`Backward`).
* **Expected healthy CUDA streams in Mix9/Mix10**:
  * Default compute stream (`streamId=7`): >99% of GPU compute (CUDA Graphs, `torch.unique`, `MultiTensorAdamW`).
  * Prefetch stream (`cuda_prefetch_batches >= 2`): async `HtoD` overlapping compute.
  * `_ema_stream`: `ModelEMA` `torch._foreach_lerp_` (~18 µs/step) overlapping next forward.
  * `make_graphed_callables` private streams: brief `1–26 µs` static-buffer grad copy/accumulate after each captured tower's backward.

---

## 3. Optimization Checklist for Mix9 / Mix10 / Future Architectures

### 3.1 Batch Size (`BS >= 4096` for SM120)
* Lightweight line-based NNUEs are heavily launch-bound at `BS=1024` (avg kernel `5–7 µs` < `10–12 µs` host launch cost → 82% bubble).
* `BS=4096` amortizes fixed per-step Python/unique/optimizer overhead by **4×**, unlocks **sublinear unique-line scaling** in `LineTable` (4× batch ≈ only ~2× unique 11-cell lines), and stabilizes large VQ codebooks (`65,536` entries get `921k` sites/step vs `230k` at `BS=1024`).
* Empirical validation:
  * Real-clock STC (`1,498` games, matched `253.95M` exposure): `v7 (BS=4096)` beat `v9.1 (BS=1024)` by **`+10.21 ± 12.12 Elo`**.
  * Upstream Rapfi configs progressed `BS=128` (2023 paper) → `BS=2048` (`mix9net-f15.yaml`) → `BS=8192` (`mix10vq-f15.yaml`).
* Watch the upper ceiling: at fixed total sample exposure, excessively huge batches (`>= 16384`) cut optimizer update steps too sharply and increase VRAM pressure on 24 GiB 5090 D v2.

### 3.2 Eliminate Hidden Layout Copies (`gather_rows_dchw`)
* Returning `[B, D, H, W, C]` from a lookup kernel and calling `.permute(0, 1, 4, 2, 3)` before `torch.cat` forces a **`944 MB/step`** strided copy (fwd + bwd) at `BS=4096`.
* Fusing the transpose directly into the Triton gather/scatter kernel (`[B*D*HW, C] ↔ contiguous [B, D, C, H, W]`) is bit-exact (`atol=0`) and alone jumped RTX 5090 throughput from **`79k → 143k samples/s`**.
* **Rule for Mix10 / future models**: inspect `CUPTI_ACTIVITY_KIND_MEMCPY` (`DtoD` MB/step) and `elementwise_kernel` ms/step; fuse any permute/pad/cast sitting on `[B, D, C, H, W]` feature maps!

### 3.3 Full-Graph Execution: Don't Leave Half the Model Eager
* `@torch.compiler.disable` on a custom lookup/table tower prevents TorchInductor `reduce-overhead` from graphing that tower.
* If the custom tower's own `make_graphed_callables` guard only matches one hardcoded shape (e.g., `BS=1024`), changing batch size silently disables graph capture and leaves **~78% of step bubbles** inside the tower (`464` eager kernels/step).
* **Fix**:
  1. Use a **single fixed bucket per batch size** (e.g., `BS=4096 → 131,072`) — **NEVER** a multi-bucket ladder (`65k/98k/131k`) when paired with `reduce-overhead` (`CUDAGraphTrees`), because switching buckets between batches changes the static output tensor address and forces `CUDAGraphTrees` to branch/re-check (`35–48 it/s → 25–29 it/s`).
  2. Never combine `make_graphed_callables` (`MOMOKU_GRAPH_LINES=1`) with `reduce-overhead` (`CUDAGraphTrees`) on **PyTorch ≥ 2.10** (`5090dv2` `torch 2.14`): nested graph pools trigger `CUDA_ERROR_ILLEGAL_ADDRESS`. On `torch >= 2.10`, use `fused_dchw + MOMOKU_GRAPH_LINES=0 + reduce-overhead` (enforced as `[FATAL]` by `preflight.py`).
  2. Never truncate an oversized batch — fall back cleanly to eager `evaluate()` and increment `graph_misses` so monitoring catches bucket overflow.
  3. Combine with `--dynamo_backend inductor --dynamo_mode reduce-overhead` for the heads & loss.
  4. Result on RTX 5090 `Mix9s`: `cuLaunchKernel` `384 → 1.0/step` (**384× ↓**), **88.6%** of kernels graphed, median step **`20.58 ms` (`90.8%` GPU Active, `199k samples/s`)**, total **6.0–7.9×** speedup over `BS=1024 default`.

### 3.4 Optimizer & EMA (Already Fast in Pinned Trainer)
* Verify the trainer's `MultiTensorAdamW` (single Triton launch, `~12 µs` GPU, 3-slot pinned pointer ring) and `ModelEMA` (`torch._foreach_lerp_` on `_ema_stream`) are active rather than PyTorch's default `AdamW(fused=True)` (which recomputes FP64 `pow(beta, step)` per thread at 1/64 rate on consumer GPUs).

### 3.5 Data Pipeline & Linux `MemFree` Trap
* Always set `num_worker: 0` with `batched_katago_numpy`, `data_pipeline.adaptation: manual`, `pin_memory: true`, `cuda_prefetch_batches: 2`, and profile-matched `decoded_cache_bytes` (`36GiB` on 5090 / `9GiB` on 5090 D v2).
* `pytorch-nnue-trainer` checks Linux `/proc/meminfo` `MemFree` (not `MemAvailable`). Heavy prior NPZ creation fills Linux page cache and triggers `PipelineCapacityError`. Clear cache before training:
  ```bash
  sync && echo 3 > /proc/sys/vm/drop_caches
  ```

---

## 4. Mandatory Automated Gates (No Silent Regressions)

1. **Fail-Fast Preflight (`training/models/mix9/preflight.py`)**:
   * Runs automatically from both `python -m training.models.mix9 train` and `training/scripts/train_mix9svq.sh` **before Stage 1 starts**.
   * Rejects non-5090/5090Dv2 GPUs, profile/VRAM mismatch, `BS < 4096`, non-`reduce-overhead`, `MOMOKU_FUSE_LINES != 1`, `MOMOKU_GRAPH_LINES != 1`, `NUM_PROCESSES != 1`, `num_worker != 0`, auto pipeline, holdout leakage, SM120+`torch<2.8` Triton VQ, and insufficient Linux `MemFree`.
2. **End-to-End 5-Step GPU Numerical Parity Gate (`tests/verify_mix9_parity.py`)**:
   * Compares the full optimized path (`fused_dchw + CUDA Graph + Inductor reduce-overhead`) against the **unmodified dense eager reference** across **5 consecutive real optimizer+EMA steps** (explicitly catching CUDA Graph stale-weight / stale-grad bugs that 1-step checks miss!).
   * Verified on RTX 5090 / 5090 D v2 @ `BS=4096`:
     * S1 `Mix9sNet`: `loss_rel = 5.35e-5`, 5-step `weight_rel = 2.05e-5`, `ema_rel = 5.13e-8`, `peak_vram = 3.28 GiB`, `12/12` graph hits.
     * S2 `Mix9sVQ` (native unique-line VQ + chunked Triton + `gather_mean4_chw` vs unmodified exact FP32 KeOps upstream, 5090 D v2): `loss_rel = 4.74e-4`, `grad_rel = 3.98e-3`, `val_cos = 0.99940`, `pol_cos = 0.99973`, `weight_rel = 1.44e-6`, `ema_rel = 9.10e-9`, `peak_vram = 2.65 GiB` (down from `7.17 GiB`), chunked Triton VQ `0 / 85,000` mismatches, steady speed **`23.94 it/s` (`98,072 samples/s`, 3.00× vs KeOps / 2.59× vs default)**.
   * Writes a SHA-256 code-fingerprinted stamp (`training/trainer/.mix9_parity_ok.json`). Any future edit to `line_table.py`, `fused_lines.py`, or native `training/trainer/model/{mixnet.py,mixnet_vq.py,ops/vector_quantization.py}` invalidates the stamp until `verify-parity` passes again.
