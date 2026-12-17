# Mix9s → Mix9sVQ · 15×15 Freestyle (RTX 5090 / 5090 D v2 Only)

This package supplies the optimized directional tower, fail-fast preflight
guardrails, and canonical `BS=4096` two-stage training recipe for **single-GPU
NVIDIA RTX 5090 (32 GiB)** and **RTX 5090 D v2 (24 GiB)** hosts on Linux/WSL2.
Legacy multi-GPU DDP and non-5090 GPU training recipes are no longer maintained.

For quick experiments on the exported v7 incumbent, see the
[fixed-feature training and head isolation checks](../../../docs/MIX9_FIXED.md).

## Why `BS=4096 + graph-fused + GPU line_encoding + Flash-VQ + reduce-overhead` Is Enforced

Nsight Systems (`nsys`) and `cProfile` profiling on RTX 5090 / 5090 D v2 (`torch==2.14.0+cu132`) revealed six compounding bottlenecks that are now eliminated end-to-end:

1. **GPU Triton 11-cell `line_encoding`** (`data_pipelines: {}`): replaces CPU `line_encoding_cpp` (`19.1 ms/batch`, `590k` GIL calls, `20.41 MB` H2D) with a bit-exact `0.02–0.05 ms` GPU Triton kernel (`0 / 3,686,400` mismatches, `3.6×` less H2D).
2. **Native Inductor `CUDAGraphTrees` Dual-Tower (`_CompiledDualTower`) + Sentinel-Padded `edges[11]`**: registers `momoku::gather_rows` / `momoku::scatter_rows` as `@torch.library.custom_op` and compiles both directional towers inside one Inductor `reduce-overhead` graph, eliminating nested `make_graphed_callables` crashes on `torch >= 2.10` while cutting un-graphed kernels `5.1×` (`504.6 → 99.2/step`), eliminating `~105k` padding atomic collisions on code `0` (`_scatter n=11`: `1.42 ms → ~0.08 ms`), and splitting `mm + bias` to avoid CUDA 13.2 `cuBLASLt`'s low-precision BF16 `addmm` epilogue at `M=131072` (`358×` smaller `mean_diff`).
3. **Coalesced Board-CTA `gather_mean4_board`** (`CB=32, num_warps=8`): coalesces `[B, 64, 225]` along contiguous `HW=225` (`8.6×` faster forward: `1.074 → 0.125 ms`).
4. **Stage 2 Zero-Sync `fast_bincount` + `apply_ste=False` + Fused L2 EMA**: eliminates 4× `torch.bincount` D2H `min/max` sync stalls (`9.13 ms/step` dead stall; `cudaMemcpyAsync` `10.34 → 0.85 ms/step`), skips the redundant discarded eager `rotate_to` while preserving exact zero-norm behavior, and fuses L2 codebook EMA updates.
5. **SM80+ CUDA PTX `mma.m16n8k16 + cp.async` Flash-VQ (`flash_vq.py`)**: Top-8 exact FP32 epilogue (`0 / 85,000` mismatches vs exact FP32) at **`4.04 ms/call`** vs `7.21 ms/call` chunked Triton 3.8 (auto-falls back to chunked Triton VQ if `nvcc` is unavailable; zero `pykeops`).
6. **Host Python Loop Wins (A/B/C)**: caches `_all_trained_parameters()`, fast-paths contiguous grad layout checks in `MultiTensorAdamW`, and merges `Mix9sNet.forward` into one Dynamo resume graph.

Together these push steady-state throughput to **`48–57 it/s` (`198k–232k samples/s`) in Stage 1** and **`31–35 it/s` (`127k–145k samples/s`) in Stage 2** — **`~24–25 min` total** for a full `v7`-exposure `48k + 14k` run on 1× RTX 5090 or 1× RTX 5090 D v2. See [docs/LINE_FUSION.md](../../../docs/LINE_FUSION.md) and [docs/GPU_OPT_PLAYBOOK.md](../../../docs/GPU_OPT_PLAYBOOK.md).

## End-to-End Throughput (Verified @ `BS=4096`, `torch 2.14.0+cu132`, Full `48k + 14k` v7 Exposure)

| Stage & Config | Host | `it/s` | `samples/s` | Speedup | Full Wall Time | Key Optimizations |
|---|---|---:|---:|---:|---:|---|
| S1 `Mix9s` (Before `BS=1024 default`) | RTX 5090 | 24.68 | 25,277 | 1.00× | 2.16 h (192k) | Unfused baseline (82.3% GPU bubble) |
| S1 `Mix9s` (`BS=4096 fused, graph=0`, PR #2) | RTX 5090 / 5090 D v2 | 16.4–34.6 | 67k–142k | 2.7–5.6× | ~23–45 min (48k) | CPU `line_encoding`, un-graphed LineTable (`505` kernels/step) |
| **S1 `Mix9s` (After · `graph-fused + GPU enc`)** | **RTX 5090** | **48.4 avg / 56.8 peak** | **198k–232k** | **7.8–9.2×** | **~16.5 min (48k)** | **GPU Triton `line_encoding` + Inductor `_CompiledDualTower` + sentinel `e11` + Board-CTA `gather_mean4` + host Wins A/B/C** |
| **S1 `Mix9s` (After · `graph-fused + GPU enc`)** | **RTX 5090 D v2** | **53.0–56.5** | **217k–232k** | **8.6–9.2×** | **~15–16 min (48k)** | **Same unified `torch 2.14.0+cu132` path** |
| S2 `Mix9sVQ` (Before `KeOps` exact FP32) | RTX 5090 D v2 | 7.99 | 32,711 | 1.00× | 29.2 min (14k) | `GpuConv1DOnDevice` = `57.77 ms/st`, DtoD `1,541 MB/st` |
| S2 `Mix9sVQ` (PR #2 `fused + triton VQ`) | RTX 5090 / 5090 D v2 | 17.5–23.9 | 72k–98k | 2.2–3.0× | ~9.8–13.3 min (14k) | Chunked Triton VQ, `torch.bincount` D2H syncs (`9.13 ms/st`) |
| **S2 `Mix9sVQ` (After · `graph-fused + Flash-VQ`)** | **RTX 5090** | **33.2 avg / 35.4 peak** | **136k–145k** | **4.2–4.4×** | **~7.0 min (14k)** | **SM80+ Top-8 `Flash-VQ` (`4.04 ms`, `0/85k` exact) + zero-sync `fast_bincount` + `apply_ste=False` + fused L2 EMA + `_CompiledDualTower`** |
| **S2 `Mix9sVQ` (After · `graph-fused + Flash-VQ`)** | **RTX 5090 D v2** | **30.9–32.2** | **127k–132k** | **3.9–4.0×** | **~7.5 min (14k)** | **Same unified `torch 2.14.0+cu132` path** |

Perfetto traces:
- Stage 1 3-way trace: https://mglyn.github.io/public-showcase/s/67557e319a3e/
- Stage 2 3-way trace: https://mglyn.github.io/public-showcase/s/b7e4a9c21f08/

## End-to-End GPU Numerical Parity Gate (`verify-parity`)

Before training after any change to `line_table.py`, `fused_lines.py`, or the native
trainer (`training/trainer/model/{mixnet.py,mixnet_vq.py,ops/vector_quantization.py}`),
run the GPU parity gate:

```bash
"$PY" -m training.models.mix9 verify-parity --profile 5090dv2
```

It validates Triton ops (`gather_rows`, `gather_rows_dchw`, `gather_mean4_chw`, `atol=0` forward),
chunked Triton VQ (`85,000 × 64` vs exact FP32 KeOps: `0 / 85,000` mismatches), and runs 5 consecutive
`BS=4096` optimizer+EMA steps for both Stage 1 (`Mix9sNet` vs unmodified dense 2D `Mapping`) and
Stage 2 (`Mix9sVQ` vs unmodified dense-expand/unique/rotate + exact FP32 KeOps), then writes a
code-fingerprinted stamp to `training/trainer/.mix9_parity_ok.json`. Pass `--require-parity` (or
`MOMOKU_REQUIRE_PARITY=1`) to `train` to hard-block runs whenever the stamp is missing or stale.

## Fail-Fast Efficiency & Hardware Guardrails (`preflight.py`)

Both `python -m training.models.mix9 train` and direct invocations of
`training/scripts/train_mix9svq.sh` run
[`training/models/mix9/preflight.py`](preflight.py) **before Stage 1 starts**
and immediately abort with a non-zero exit code on any misconfiguration:

* **GPU & Profile**: Requires CUDA on an RTX 5090 / RTX 5090 D v2 (SM 12.x),
  `NUM_PROCESSES=1`, and VRAM matching `--profile` (`5090`: 28–36 GiB,
  `5090dv2`: 20–28 GiB). Rejects SM120 Triton VQ (`accelerated_search=true`) on
  PyTorch `< 2.8`.
* **Anti-Bubble Throughput**: Requires `batch_size >= 4096`,
  `DYNAMO_BACKEND=inductor`, `STAGE1_DYNAMO_MODE=reduce-overhead`,
  `STAGE2_DYNAMO_MODE=reduce-overhead`, `MOMOKU_FUSE_LINES=1`, and rejects the
  silent no-op `MOMOKU_GRAPH_LINES=1` when `batch_size != 1024`.
* **Data Pipeline & Linux `MemFree`**: Requires `num_worker == 0` for
  `batched_katago_numpy`, `data_pipeline.adaptation == manual`,
  `decoded_cache_bytes >= 8GiB`, `decode_workers >= 4`, `pin_memory == true`,
  `cuda_prefetch_batches >= 1`, `apply_symmetry == true` on train (`false` on
  val), zero train/val overlap, zero holdout (`stc_tune_256`/`ltc_validate_256`)
  references, and checks `/proc/meminfo` `MemFree >= decoded_cache_bytes + 2 GiB`
  (with a clear `sync && echo 3 > /proc/sys/vm/drop_caches` hint when Linux page
  cache would trigger `PipelineCapacityError`).
* **Controlled Ablations**: Pass `--allow-inefficient` (or
  `MOMOKU_ALLOW_INEFFICIENT=1`) ONLY when intentionally profiling slower settings
  (e.g., `BS=1024` baselines). Safety/correctness errors (`num_worker != 0`,
  overlap, holdout leakage, profile/VRAM mismatch, low `MemFree`, bad VQ args)
  can **never** be bypassed.

## Prepare the unified `torch==2.14.0+cu132` environment

The full Mix9/Mix9sVQ trainer is maintained directly in `training/trainer/` (no external
clone, `git apply` patches, or `pykeops` required). Run the unified installer once
(aligned with `vLLM main`: `Python 3.12 + torch==2.14.0+cu132 + triton 3.8.0`):

```bash
# Start in the momoku-infra root (see AGENTS.md for full Env -> KataGomo -> Train guide).
bash scripts/pipeline.sh env
bash scripts/pipeline.sh doctor
```

## Train and export

Data roots may use either the v7 layout (`mcts_v5`, `mcts_inc`, `ab_w1`, `ab_w2`
+ `vdata_mcts`, `vdata_ab`), a simple `train/` + `val/` layout, or explicit
`--train-dirs` / `--val-dirs`. `--trainer` defaults to `training/trainer/`.

```bash
export DATA=/path/to/dataset
export RUN="$HOME/momoku-runs"

# Dedicated RTX 5090 (32 GiB, unified Python 3.12 + torch==2.14.0+cu132)
bash scripts/pipeline.sh parity 5090
bash scripts/pipeline.sh train 5090 "$DATA" "$RUN/5090-full" full

# Shared RTX 5090 D v2 (24 GiB, canhazgpu, unified Python 3.12 + torch==2.14.0+cu132)
gpu run -g 1 -n mix9-parity -- bash scripts/pipeline.sh parity 5090dv2
gpu run -g 1 -n mix9-full   -- bash scripts/pipeline.sh train 5090dv2 "$DATA" "$RUN/dv2-full" full
```

| Profile | GPU & VRAM | LineTable | Inductor Mode | VQ Backend | Host Cache (`decoded_cache_bytes`) |
|---|---|---|---|---|---|
| `5090` | RTX 5090 (32 GiB) | `graph-fused` (`Inductor CUDAGraphTrees`) | `reduce-overhead` | `flash` (SM80+ PTX, Triton fallback) | `36GiB` (`48GiB` budget, 8 workers) |
| `5090dv2` | RTX 5090 D v2 (24 GiB) | `graph-fused` (`Inductor CUDAGraphTrees`) | `reduce-overhead` | `flash` (SM80+ PTX, Triton fallback) | `9GiB` (`20GiB` budget, 6 workers) |

| Mode (`BS=4096`) | S1 steps | S2 steps | Sample exposure | Purpose |
|---|---:|---:|---:|---|
| `pilot` | 128 | 64 | 0.52M / 0.26M | Fast end-to-end smoke test (EMA handoff + export only) |
| `full` (default) | 48,000 | 14,000 | 196.61M / 57.34M | Full-convergence production training (~24–25 min on 5090 / 5090 D v2) |

The run directory contains `recipe.json`, `stage1.yaml`, `stage2.yaml`,
`mix9s/`, `mix9svq/`, `model.bin.lz4` and `model.sha256`. To resume Stage 2,
repeat the exact same command with `--resume`.

```bash
OUT="$RUN/5090-full"
(cd "$OUT" && sha256sum -c model.sha256)
"$ENGINE" bench --depth 3 --nnue "$OUT/model.bin.lz4"
```

## Implementation

* [preflight.py](preflight.py) enforces RTX 5090 / 5090 D v2 hardware,
  anti-bubble efficiency, data-pipeline, and Linux `MemFree` checks.
* [line_table.py](line_table.py) derives shorter contexts and reuses features.
* [fused_lines.py](fused_lines.py) implements the Triton masked forward gather
  and FP32 atomic backward scatter.
* [train_mix9svq.sh](../../scripts/train_mix9svq.sh) runs `preflight.py`,
  trains S1, validates the exact final S1 EMA, trains S2, and exports `.bin.lz4`.
