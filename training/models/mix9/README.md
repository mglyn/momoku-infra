# Mix9s → Mix9sVQ · 15×15 Freestyle (RTX 5090 / 5090 D v2 Only)

This package supplies the optimized directional tower, Full-Step CUDA Graph
runner, fail-fast preflight/parity/dataset-audit guardrails, and verified
two-stage training recipe (**Stage 1 `BS=2048 × 400k` → Stage 2 `BS=8192 × 40k`**)
for **single-GPU NVIDIA RTX 5090 (32 GiB)** and **RTX 5090 D v2 (24 GiB)**
hosts on Linux/WSL2. Legacy multi-GPU DDP and non-5090 GPU training recipes are
no longer maintained.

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

Together with **Full-Step CUDA Graph** (`FullStepGraphRunner`, capturing batch gather + forward + loss + backward + grad-clip + AdamW + EMA inside one graph per step), steady-state throughput reaches **`~175 it/s` (`~359k samples/s`) in Stage 1 (`BS=2048`)** and **`~47 it/s` (`~387k samples/s`) in Stage 2 (`BS=8192`)** — **`~52 min` total** for the full verified `400k + 40k` schedule on 1× RTX 5090. See [docs/LINE_FUSION.md](../../../docs/LINE_FUSION.md) and [docs/GPU_OPT_PLAYBOOK.md](../../../docs/GPU_OPT_PLAYBOOK.md).

## End-to-End Throughput (Verified on RTX 5090 / 5090 D v2, `torch 2.14.0+cu132`)

Current default production schedule (`FullStepGraphRunner` + `gpu_katago_tensor` + `Flash-VQ`):
- **Stage 1 (`mix9s`, `BS=2048`, `400k` steps)**: `~175.7 it/s` (`~360k samples/s`, `~38 min`)
- **Stage 2 (`mix9svq`, `BS=8192`, `40k` steps, `rotation_trick=false`)**: `~47.2 it/s` (`~387k samples/s`, `~14 min`)

Historical `BS=4096` kernel-optimization comparison (`48k + 14k` v7 exposure):

| Stage & Config | Host | `it/s` | `samples/s` | Speedup | Full Wall Time | Key Optimizations |
|---|---|---:|---:|---:|---:|---|
| S1 `Mix9s` (Before `BS=1024 default`) | RTX 5090 | 24.68 | 25,277 | 1.00× | 2.16 h (192k) | Unfused baseline (82.3% GPU bubble) |
| S1 `Mix9s` (`BS=4096 fused, graph=0`, PR #2) | RTX 5090 / 5090 D v2 | 16.4–34.6 | 67k–142k | 2.7–5.6× | ~23–45 min (48k) | CPU `line_encoding`, un-graphed LineTable (`505` kernels/step) |
| **S1 `Mix9s` (After · `gpu_katago_tensor + graph-fused`)** | **RTX 5090** | **66.8–67.3** | **274k–276k** | **10.9×** | **~11.9 min (48k)** | **GPU-resident compact tensor dataset (`0.069 ms/b`, `0` GIL) + Triton unpack/D4 + GPU `line_encoding` + Inductor `_CompiledDualTower`** |
| **S1 `Mix9s` (After · `graph-fused + GPU enc`)** | **RTX 5090 D v2** | **53.0–56.5+** | **217k–232k+** | **8.6–9.2×** | **~15 min (48k)** | **Same unified `torch 2.14.0+cu132` path** |
| S2 `Mix9sVQ` (Before `KeOps` exact FP32) | RTX 5090 D v2 | 7.99 | 32,711 | 1.00× | 29.2 min (14k) | `GpuConv1DOnDevice` = `57.77 ms/st`, DtoD `1,541 MB/st` |
| S2 `Mix9sVQ` (PR #2 `fused + triton VQ`) | RTX 5090 / 5090 D v2 | 17.5–23.9 | 72k–98k | 2.2–3.0× | ~9.8–13.3 min (14k) | Chunked Triton VQ, `torch.bincount` D2H syncs (`9.13 ms/st`) |
| **S2 `Mix9sVQ` (After · `gpu_katago_tensor + Flash-VQ`)** | **RTX 5090** | **41.3–41.5** | **169k–170k** | **5.2×** | **~5.6 min (14k)** | **`gpu_katago_tensor` (`98–99%` GPU, `475W`) + SM80+ Top-8 `Flash-VQ` (`4.04 ms`, `0/85k` exact) + zero-sync `fast_bincount`** |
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
Flash-VQ / chunked Triton VQ (`85,003 × 64` vs exact FP32: `0 / 85,003` mismatches), and runs 5 consecutive
optimizer+EMA steps matching the default production stage batch sizes (**Stage 1 `BS=2048`** `Mix9sNet` vs unmodified dense 2D `Mapping`, and
**Stage 2 `BS=8192`** `Mix9sVQ` with `rotation_trick=False` vs unmodified eager reference), then writes a
code-fingerprinted per-stage stamp to `training/trainer/.mix9_parity_ok.json`. Pass `--require-parity` (or
`MOMOKU_REQUIRE_PARITY=1`) to `train` to hard-block runs whenever the stamp is missing, stale, or mismatched in stage batch sizes (and pass `--rotation-trick` to `verify-parity` when testing the rotation-trick path).

## Fail-Fast Efficiency & Hardware Guardrails (`preflight.py`)

Both `python -m training.models.mix9 train` and direct invocations of
`training/scripts/train_mix9svq.sh` run
[`training/models/mix9/preflight.py`](preflight.py) **before Stage 1 starts**
and immediately abort with a non-zero exit code on any misconfiguration:

* **GPU & Profile**: Requires CUDA on an RTX 5090 / RTX 5090 D v2 (SM 12.x),
  `NUM_PROCESSES=1`, and VRAM matching `--profile` (`5090`: 28–36 GiB,
  `5090dv2`: 20–28 GiB). Rejects SM120 Triton VQ (`accelerated_search=true`) on
  PyTorch `< 2.8`.
* **Anti-Bubble Throughput**: Requires `batch_size >= 2048` (Stage 1) and
  `batch_size >= 4096` (Stage 2), `DYNAMO_BACKEND=inductor`,
  `STAGE1_DYNAMO_MODE=reduce-overhead`, `STAGE2_DYNAMO_MODE=reduce-overhead`,
  `MOMOKU_FUSE_LINES=1`, and rejects the unsafe legacy `MOMOKU_FUSE_LINES=0` +
  `MOMOKU_GRAPH_LINES=1` combination on `torch >= 2.10`.
* **Dataset Audit & Data Pipeline**: With `--require-dataset-audit` (or
  `MOMOKU_REQUIRE_DATASET_AUDIT=1`), verifies `audit.json` (`pass == true`) and
  recomputes on-disk SHA-256 of every `.npz` shard before training. Rejects
  ancestor-descendant train/val directory overlap and holdout references
  (`stc_tune_256`/`ltc_validate_256`). Requires `num_worker == 0` for
  `gpu_katago_tensor` / `batched_katago_numpy`, `apply_symmetry == true` on
  train (`false` on val), and checks Linux `MemFree` for `batched_katago_numpy`.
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

Data roots may use a flat audited dataset directory from `datagen/build_dataset.py`
(passing external `--val-dirs` and `--require-dataset-audit`), a `train/` + `val/`
layout, the legacy v7 layout, or explicit `--train-dirs` / `--val-dirs`.
`--trainer` defaults to `training/trainer/`.

```bash
export DATA=/path/to/audited_dataset
export RUN="$HOME/momoku-runs"

# Dedicated RTX 5090 (32 GiB, unified Python 3.12 + torch==2.14.0+cu132)
bash scripts/pipeline.sh parity 5090
bash scripts/pipeline.sh train 5090 "$DATA" "$RUN/5090-full" full \
  --val-dirs /path/to/vdata_mcts /path/to/vdata_ab --require-dataset-audit

# Shared RTX 5090 D v2 (24 GiB, canhazgpu, unified Python 3.12 + torch==2.14.0+cu132)
gpu run -g 1 -n mix9-parity -- bash scripts/pipeline.sh parity 5090dv2
gpu run -g 1 -n mix9-full   -- bash scripts/pipeline.sh train 5090dv2 "$DATA" "$RUN/dv2-full" full \
  --val-dirs /path/to/vdata_mcts /path/to/vdata_ab --require-dataset-audit
```

| Profile | GPU & VRAM | LineTable | Inductor Mode | VQ Backend | Host Cache (`decoded_cache_bytes`) |
|---|---|---|---|---|---|
| `5090` | RTX 5090 (32 GiB) | `graph-fused` (`FullStepGraphRunner` + Inductor) | `reduce-overhead` | `flash` (SM80+ PTX, Triton fallback) | `36GiB` (`48GiB` budget, 8 workers) |
| `5090dv2` | RTX 5090 D v2 (24 GiB) | `graph-fused` (`FullStepGraphRunner` + Inductor) | `reduce-overhead` | `flash` (SM80+ PTX, Triton fallback) | `9GiB` (`20GiB` budget, 6 workers) |

| Mode (Default `S1 BS=2048` / `S2 BS=8192`) | S1 steps | S2 steps | Default Schedule | Purpose |
|---|---:|---:|---|---|
| `pilot` | 128 | 64 | `lr=1e-3`, `step`, `ema=0.9999`, `rot=false` | Fast end-to-end smoke test (mid-run val + EMA handoff + export) |
| `full` (default) | 400,000 | 40,000 | `lr=1e-3`, `step(10k/2k, ×0.9)`, `ema=0.9999`, `vq_ema=0.995`, `rot=false` | Full-convergence production training (~52 min on 1× RTX 5090) |

Override individual flags (`--s1-batch-size`, `--s2-batch-size`, `--s1-lr`, `--s2-lr`, `--ema-decay`, `--vq-ema-decay`, `--lr-scheduler`, `--rotation-trick`, `--s1-iterations`, `--s2-iterations`) for single-variable ablations.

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
