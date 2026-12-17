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
  2. Never combine legacy unfused `make_graphed_callables` (`MOMOKU_FUSE_LINES=0 + MOMOKU_GRAPH_LINES=1`) with `reduce-overhead` (`CUDAGraphTrees`) on **PyTorch ≥ 2.10** (`torch 2.14.0+cu132`): nested graph pools trigger `CUDA_ERROR_ILLEGAL_ADDRESS`. Instead, register `momoku::gather_rows` / `momoku::scatter_rows` via `@torch.library.custom_op` and compile BOTH directional towers inside one `_CompiledDualTower` with `torch.compile(..., backend="inductor", mode="reduce-overhead")` + `torch.compiler.cudagraph_mark_step_begin()` (`MOMOKU_FUSE_LINES=1 + MOMOKU_GRAPH_LINES=1`, `backend="graph-fused"`). Also append a sentinel row `[pad, pad, pad]` to `edges[11]` so bucket-padded indices skip `tl.atomic_add` on code `0` (`_scatter n=11`: `1.42 ms → ~0.08 ms/step`), and separate `F.linear(..., None) + bias` to avoid CUDA 13.2 `cuBLASLt`'s low-precision BF16 `addmm` epilogue at `M=131072` (`358×` smaller `mean_diff`, zero extra kernel launches under Inductor).
  3. Never truncate an oversized batch — fall back cleanly to eager `evaluate_unique()` and increment `graph_misses` so monitoring catches bucket overflow.
  4. Combine with `--dynamo_backend inductor --dynamo_mode reduce-overhead` for the heads & loss, GPU Triton `line_encoding` (`data_pipelines: {}`, `393×` faster than CPU `line_encoding_cpp` and `3.6×` less H2D), Board-CTA `gather_mean4_board` (`8.6×` faster forward), zero-sync `fast_bincount` (eliminates `9.13 ms/step` of Stage 2 D2H `min/max` stalls), `apply_ste=False` (preserving exact zero-norm semantics), and SM80+ Top-8 `Flash-VQ` (`4.04 ms/call`, `0 / 85,000` exact).
  5. Verified result on unified `torch==2.14.0+cu132`:
     - **RTX 5090 (32 GiB)**: S1 **`48.4 avg / 56.8 peak it/s`** (`198k–232k samples/s`, `17.6 ms/step` peak), S2 **`33.2 avg / 35.4 peak it/s`** (`136k–145k samples/s`, `28.3 ms/step` peak), full `48k + 14k` in **`~24–25 min`**.
     - **RTX 5090 D v2 (24 GiB)**: S1 **`53.0–56.5 it/s`** (`217k–232k samples/s`), S2 **`30.9–32.2 it/s`** (`127k–132k samples/s`), full `48k + 14k` in **`~23–25 min`**.

### 3.4 Optimizer & EMA (Already Fast in Pinned Trainer)
* Verify the trainer's `MultiTensorAdamW` (single Triton launch, `~12 µs` GPU, 3-slot pinned pointer ring) and `ModelEMA` (`torch._foreach_lerp_` on `_ema_stream`) are active rather than PyTorch's default `AdamW(fused=True)` (which recomputes FP64 `pow(beta, step)` per thread at 1/64 rate on consumer GPUs).

### 3.5 Data Pipeline: Eliminating Python GIL Bottleneck (`gpu_katago_tensor`)
* Even after moving 11-cell `line_encoding` to GPU, `batched_katago_numpy` (`backend=packed`) still runs 8–16 Python threads in the same process for `np.unpackbits`, CPU D4 symmetry, policy normalization, and windowed shuffle — contending on the Python GIL (`16.8–18.1 ms/batch`, `p95 = 50–154 ms` on a 2.1 GHz Xeon, capping RTX 5090 Stage 1 at `38–42 it/s` and `57%` GPU utilization).
* **Fix (`dataset_type: gpu_katago_tensor`)**:
  * Packs the entire dataset losslessly at **521 B/row** (`board_packed [N,2,29] uint8`, `stm [N,1] int8`, `value [N,3] fp32`, `policy [N,225] int16` = **`6.26 GiB`** for 12.89M rows), loading 263 shards once at startup in ~15–22 s.
  * Auto-tiers into **GPU VRAM** when it fits with ≥10 GiB headroom (0 CPU threads, 0 GIL, 0 H2D traffic), or **Pinned Host RAM** for >25M–100M row datasets (single C++ gather + async H2D of 2.1 MB/batch).
  * Fuses gather, bit-unpack, per-sample random D4 8-symmetry, and `policy / (sum + 1e-9)` into one **`0.069 ms/batch` (`14,419 it/s`, 262× faster)** Triton kernel, verified bit-exact against `KatagoNumpyDataset` across all 8 D4 symmetries.
  * **Verified full 263-shard `DS-v7` throughput on RTX 5090**:
    * Stage 1 (`Mix9s`): **`66.8–67.3 it/s`** (`274k–276k samples/s`, `14.9 ms/step`, 48k steps in **`~11.9 min`**)
    * Stage 2 (`Mix9sVQ + Flash-VQ`): **`41.3–41.5 it/s`** (`170k samples/s`, **`98–99%` GPU util**, **`475 W`**, `11.0 GiB` VRAM, 14k steps in **`~5.6 min`**)
* Legacy `--dataset-type batched_katago_numpy` remains supported for ablations (note Linux `/proc/meminfo` `MemFree` requirement and `sync && echo 3 > /proc/sys/vm/drop_caches`).

---

## 4. Mandatory Automated Gates (No Silent Regressions)

1. **Fail-Fast Preflight (`training/models/mix9/preflight.py`)**:
   * Runs automatically from both `python -m training.models.mix9 train` and `training/scripts/train_mix9svq.sh` **before Stage 1 starts**.
   * Rejects non-5090/5090Dv2 GPUs, profile/VRAM mismatch, `BS < 4096`, non-`reduce-overhead`, `MOMOKU_FUSE_LINES != 1`, `MOMOKU_GRAPH_LINES != 1`, `NUM_PROCESSES != 1`, `num_worker != 0`, auto pipeline, holdout leakage, SM120+`torch<2.8` Triton VQ, and insufficient Linux `MemFree`.
2. **End-to-End 5-Step GPU Numerical Parity Gate (`tests/verify_mix9_parity.py`)**:
   * Compares the full optimized path (`fused_dchw + CUDA Graph + Inductor reduce-overhead`) against the **unmodified dense eager reference** across **5 consecutive real optimizer+EMA steps** (explicitly catching CUDA Graph stale-weight / stale-grad bugs that 1-step checks miss!).
   * Verified on unified `torch==2.14.0+cu132` (`BS=4096`, `fused=1, graph=1, reduce-overhead, vq=flash`, GPU `line_encoding`, `0 / 85,000` Triton & Flash-VQ exactness):
     * **RTX 5090** (real `blended_v7/mcts_v5`):
       * S1 `Mix9sNet`: `loss_rel = 1.96e-4`, `w_rel = 3.62e-5`, `ema_rel = 1.11e-7`, `peak_vram = 2.82 GiB`, `12/12` graph hits (`[FP32 step1] loss_rel = 2.46e-6`, `grad_cos = 1.000024`).
       * S2 `Mix9sVQ`: `loss_rel = 4.01e-4`, `grad_rel = 3.79e-3`, `val_cos = 0.99818`, `pol_cos = 0.99945`, `w_rel = 1.26e-6`, `ema_rel = 9.20e-9`, `peak_vram = 3.18 GiB`, `12/12` graph hits.
     * **RTX 5090 D v2** (`pipeline.sh parity 5090dv2`):
       * S1 `Mix9sNet`: `loss_rel = 2.58e-4`, `w_rel = 1.54e-5`, `ema_rel = 6.05e-8`, `peak_vram = 2.82 GiB`, `12/12` graph hits (`[FP32 step1] loss_rel = 8.03e-6`, `grad_cos = 1.000007`).
       * S2 `Mix9sVQ`: `loss_rel = 4.96e-4`, `grad_rel = 4.36e-3`, `val_cos = 0.99881`, `pol_cos = 0.99966`, `w_rel = 1.34e-6`, `ema_rel = 9.37e-9`, `peak_vram = 3.08 GiB`, `12/12` graph hits.
   * Writes a SHA-256 code-fingerprinted stamp (`training/trainer/.mix9_parity_ok.json`). Any future edit to `line_table.py`, `fused_lines.py`, or native `training/trainer/model/{mixnet.py,mixnet_vq.py,ops/vector_quantization.py}` invalidates the stamp until `verify-parity` passes again.
