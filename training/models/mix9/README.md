# Mix9s → Mix9sVQ · 15×15 Freestyle (RTX 5090 / 5090 D v2 Only)

This package supplies the optimized directional tower, fail-fast preflight
guardrails, and canonical `BS=4096` two-stage training recipe for **single-GPU
NVIDIA RTX 5090 (32 GiB)** and **RTX 5090 D v2 (24 GiB)** hosts on Linux/WSL2.
Legacy multi-GPU DDP and non-5090 GPU training recipes are no longer maintained.

For quick experiments on the exported v7 incumbent, see the
[fixed-feature training and head isolation checks](../../../docs/MIX9_FIXED.md).

## Why `BS=4096 + graph-fused + reduce-overhead` Is Enforced

Nsight Systems (`nsys`) profiling on RTX 5090 showed that the older
`BS=1024 + graph + dynamo=default` setup left all Value/Policy heads, FakeQuant,
loss, and optimizer launches outside CUDA Graphs (`384 cuLaunchKernel/step`,
**82.3% GPU bubble**, only `25,277 samples/s`). Switching to
`BS=4096 + MOMOKU_FUSE_LINES=1 (gather_rows_dchw) + MOMOKU_GRAPH_LINES=1 + --dynamo_mode reduce-overhead`
eliminates `944 MB/step` of strided permute/cat copies, cuts `cuLaunchKernel` by
**384×** (`384 → 1.0/step`), runs **88.6%** of kernels inside CUDA Graphs, and
reaches **90.8% median-step GPU Active** (**`152k–199k samples/s`** in S1,
**`39k–40k samples/s`** in S2 — ~41–46 min total for a full `v7`-exposure
`48k + 14k` run on 1× RTX 5090). See
[docs/LINE_FUSION.md](../../../docs/LINE_FUSION.md).

## End-to-End Throughput (Verified @ `BS=4096`, Full `48k + 14k` v7 Exposure)

| Stage & Config | Host | `it/s` | `samples/s` | Speedup | Full Wall Time | Key Optimizations |
|---|---|---:|---:|---:|---:|---|
| S1 `Mix9s` (Before `BS=1024 default`) | RTX 5090 | 24.68 | 25,277 | 1.00× | 2.16 h (192k) | Unfused baseline (82.3% GPU bubble) |
| **S1 `Mix9s` (`BS=4096 fused + graph + ro`)** | **RTX 5090** | **37.2–48.6 (p50)** | **152k–199k** | **6.0–7.9×** | **~17–22 min (48k)** | `LineTable` CUDA Graph + `gather_mean4_chw` + `reduce-overhead` (90.8% GPU Active) |
| **S1 `Mix9s` (`BS=4096 fused + ro`)** | **RTX 5090 D v2** | **~28.6** | **~117k** | **4.6×** | **~27 min (48k)** | `fused=1, graph=0, reduce-overhead` (`torch 2.14`) |
| S2 `Mix9sVQ` (Before `KeOps` exact FP32) | RTX 5090 D v2 | 7.99 | 32,711 | 1.00× | 29.2 min (14k) | `GpuConv1DOnDevice` = `57.77 ms/st` (54.5% GPU), DtoD `1,541 MB/st` |
| S2 `Mix9sVQ` (Before `5090dv2` default) | RTX 5090 D v2 | 9.24 | 37,834 | 1.16× | 25.3 min (14k) | `mapping1` >65,536 silently fell back to KeOps (`37.36 ms`), DtoD `1,574 MB/st` |
| **S2 `Mix9sVQ` (After · Native Optimized)** | **RTX 5090 D v2** | **23.94** | **98,072** | **3.00× (2.59× vs def)** | **~9.7 min (14k)** | **Chunked Triton VQ (`9.85 ms`, 0 KeOps) + Unique-Line VQ/Rotate + `gather_mean4_chw` (DtoD `178 MB/st`, Sync `0.59 ms/st`, Peak VRAM `7.17 → 2.65 GiB`)** |

Perfetto traces:
- Stage 1 3-way trace: https://mglyn.github.io/public-showcase/s/67557e319a3e/
- Stage 2 3-way trace: https://mglyn.github.io/public-showcase/s/b7e4a9c21f08/ (mirror: https://129.211.211.114/nnue/s2-trace/)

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

## Prepare the native in-repo trainer

The full Mix9/Mix9sVQ trainer is maintained directly in `training/trainer/` (no external
clone or `git apply` patches required). Install Python dependencies and build the C++
`line_encoding_cpp` extension once:

```bash
# Start in the momoku-infra root.
python -m venv --system-site-packages training/trainer/.venv
PY="training/trainer/.venv/bin/python"
"$PY" -m pip install pybind11 numpy accelerate configargparse pyyaml tqdm tensorboard lz4 pykeops
"$PY" -m training.models.mix9 prepare --build-ext
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD:$PWD/training/trainer" "$PY" tests/verify_line_table.py
```

On WSL2, include `/usr/lib/wsl/lib` in `LD_LIBRARY_PATH` and `LIBRARY_PATH`.

## Train and export

Data roots may use either the v7 layout (`mcts_v5`, `mcts_inc`, `ab_w1`, `ab_w2`
+ `vdata_mcts`, `vdata_ab`), a simple `train/` + `val/` layout, or explicit
`--train-dirs` / `--val-dirs`. `--trainer` defaults to `training/trainer/`.

```bash
export DATA=/path/to/dataset
export RUN="$HOME/momoku-runs"

# Dedicated RTX 5090 (32 GiB, PyTorch 2.7 / CUDA 12.8)
"$PY" -m training.models.mix9 train --data "$DATA" \
    --output "$RUN/5090-full" --profile 5090 --mode full --require-parity

# Shared RTX 5090 D v2 (24 GiB, canhazgpu, PyTorch 2.14 / CUDA 13.0)
gpu run -g 1 -n mix9-full -- "$PY" -m training.models.mix9 train \
    --data "$DATA" --output "$RUN/dv2-full" \
    --profile 5090dv2 --mode full --require-parity
```

| Profile | GPU & VRAM | LineTable | Inductor Mode | VQ Backend | Host Cache (`decoded_cache_bytes`) |
|---|---|---|---|---|---|
| `5090` | RTX 5090 (32 GiB) | `graph-fused` (`dchw + graph`) | `reduce-overhead` | `keops` | `36GiB` (`48GiB` budget, 8 workers) |
| `5090dv2` | RTX 5090 D v2 (24 GiB) | `fused` (`dchw`, `graph=0`) | `reduce-overhead` | `triton` | `9GiB` (`20GiB` budget, 6 workers) |

| Mode (`BS=4096`) | S1 steps | S2 steps | Sample exposure | Purpose |
|---|---:|---:|---:|---|
| `pilot` | 128 | 64 | 0.52M / 0.26M | Fast end-to-end smoke test (EMA handoff + export only) |
| `full` (default) | 48,000 | 14,000 | 196.61M / 57.34M | Full-convergence production training (~53 min on 5090) |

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
