# Mix9s directional line reuse, Triton and CUDA Graphs

This opt-in training experiment targets the standard 15×15 basicns mapping.
It does not change the exported engine format. Keep the original trainer for
official controls. These tests cover single-GPU S1, BF16, global batch 1024.

## Results on 2026-12-17 (`nsys` GPU Bubble Elimination: `BS=4096 + fused + reduce-overhead`)

Nsight Systems (`nsys 2025.1.1`) tracing of the `BS=1024, graph=1, fused=0, dynamo=default`
baseline on RTX 5090 (SM120, PyTorch 2.7.0+cu128) revealed that while `LineTable`
hit its CUDA Graph 100% (`240/240`, active lines p50 = `30,971`), all un-graphed
heads, FakeQuant, loss, and optimizer ops issued `973` kernels/step
(`384 cuLaunchKernel` + `171 cudaLaunchKernel`), leaving **82.3% GPU bubble**
(`9.32 ms` active vs `43.31 ms` idle per step).

Switching to **`BS=4096 + MOMOKU_FUSE_LINES=1 + --dynamo_mode reduce-overhead`**
cuts `cuLaunchKernel` by **4.3×** (`384 → 90/step`) and yields a **3.13×**
end-to-end throughput gain on RTX 5090:

| Stage & Config (RTX 5090) | Batch | `LineTable` | Inductor Mode | `it/s` | `samples/s` | Speedup | Full `v7`-Equiv Wall Time |
|---|---:|---|---|---:|---:|---:|---:|
| S1 Baseline (`Before`) | 1024 | `graph=1, fused=0` | `default` | 24.68 | 25,277 | 1.00× | 2.16 h (192k) |
| S1 + `reduce-overhead` | 1024 | `graph=1, fused=0` | `reduce-overhead` | 42.04 | 43,053 | 1.70× | 1.27 h (192k) |
| S1 `BS=4096` table | 4096 | `graph=0, fused=0` | `default` | 13.79 | 56,480 | 2.23× | 58.0 min (48k) |
| S1 `BS=4096` fused | 4096 | `graph=0, fused=1` | `default` | 14.91 | 61,074 | 2.42× | 53.7 min (48k) |
| S1 `BS=4096` table + `ro` | 4096 | `graph=0, fused=0` | `reduce-overhead` | 17.92 | 73,410 | 2.90× | 44.6 min (48k) |
| **S1 `BS=4096` fused + `ro` (Mid)** | 4096 | `graph=0, fused=1` | `reduce-overhead` | 19.30 | 79,073 | 3.13× | 41.4 min (48k) |
| S1 `BS=4096` `fused_dchw` + `ro` | 4096 | `graph=0, fused_dchw=1` | `reduce-overhead` | 34.83 | 142,676 | 5.64× | 23.0 min (48k) |
| **S1 `BS=4096` `fused_dchw` + `graph` + `ro` (Final)** | **4096** | **`graph=1, fused_dchw=1`** | **`reduce-overhead`** | **37.2–48.6 (p50)** | **152,000–198,981** | **6.0–7.9×** | **~17–22 min (48k)** |
| S2 VQ (KeOps) default | 4096 | `graph=0, fused=0` | `default` | 8.13 | 33,288 | — | 28.7 min (14k) |
| S2 VQ (KeOps) `fused_dchw` + `graph` + `ro` | 4096 | `graph=1, fused_dchw=1` | `reduce-overhead` | 9.53–9.81 | 39,041–40,182 | 1.20× | ~24 min (14k) |
| S2 VQ (RTX 5090 D v2, Before KeOps) | 4096 | `graph=0, fused=1` | `reduce-overhead` | 7.99 | 32,711 | 1.00× | 29.2 min (14k) |
| S2 VQ (RTX 5090 D v2, Before Default m1-KeOps) | 4096 | `graph=0, fused=1` | `reduce-overhead` | 9.24 | 37,834 | 1.16× | 25.3 min (14k) |
| **S2 VQ (RTX 5090 D v2, Native Optimized)** | **4096** | **`graph=0, mean4 + unique-VQ + chunked Triton`** | **`reduce-overhead`** | **23.94** | **98,072** | **3.00× (2.59× vs def)** | **~9.7 min (14k)** |

### Stage 2 CUPTI Root-Cause Breakdown (RTX 5090 D v2, `BS=4096`, `2026-12-17`)

CUPTI tracing on `Mix9sVQ` (`whj`, PyTorch `2.14.0+cu130`, real S1 48k EMA, `subsets/half`) uncovered three bottlenecks that were integrated directly into `training/trainer/`:
1. **Silent `max_queries=65536` KeOps fallback (`-30 ms/step`)**: `mapping1` unique 11-cell lines (~70k–105k at `BS=4096`) exceeded `max_queries=65536` in `vector_quantization.py` and fell back to `GpuConv1DOnDevice` (`37.36 ms/st`, 41.4% of GPU time), while `mapping2` (≤65k) took only `4.13 ms` on Triton. Evenly chunking queries >65,536 keeps both mappings 100% on Triton (`9.85 ms` total, `0 / 85,000` argmin mismatches vs exact FP32 KeOps).
2. **Duplicate expand → `torch.unique` → `3.69M` `rotate_to` round-trip (`-23 ms/step`)**: Running `clamp → VQ → rotate_to → clamp → fake_quant` directly on `LineTable.unique_features` (~70k rows, 26× less work) cut host sync from `13.30 → 0.59 ms/st` (`-95.6%`) and eliminated 2 duplicate `torch.unique` calls.
3. **Fused 4-direction `gather_mean4_chw` (`-1.40 GB/step` DtoD, `-63%` peak VRAM)**: Eliminated `aten::cat` (`2×471.9 MB`) + `SplitBackward0` (`2×235.9 MB`) + permute copies: DtoD fell `1,574 → 178 MB/st` (`8.85× ↓`), GPU Busy fell `90.14 → 25.75 ms/st` (`3.50× ↓`), and `verify-parity` peak VRAM fell `7.17 → 2.65 GiB`.

Interactive Stage 2 3-way Perfetto trace: https://mglyn.github.io/public-showcase/s/b7e4a9c21f08/ (mirror: https://129.211.211.114/nnue/s2-trace/).

With `gather_rows_dchw` (direct coalesced `[B, 2, C, H, W]` output, removing `944 MB/step` of strided permute+cat traffic) plus `BS=4096` `LineTable` CUDA Graph bucket replay (`65k/98k/131k`), `cuLaunchKernel` drops **384×** (`384 → 1.0/step`, leaving only `MultiTensorAdamW`), **811 / 915 kernels (88.6%)** execute inside CUDA Graphs, and median-step GPU Active reaches **90.8%** (`18.69 ms / 20.58 ms`, `0` gaps ≥ 0.8 ms).

End-to-end GPU numerical parity (`tests/verify_mix9_parity.py`, 5 consecutive steps @ `BS=4096` vs unmodified dense 2D `Mapping` / eager VQ on RTX 5090):
- Triton ops (`gather_rows` + `gather_rows_dchw`): forward bit-exact (`0.0`), backward FP32 ≤ `9.5e-6`, BF16 `0.0`.
- Stage 1 `Mix9sNet`: `loss_rel = 5.35e-5`, `pol_cos = 0.999812`, 5-step `weight_rel_l2 = 2.05e-5`, `ema_rel_l2 = 5.13e-8`, `peak_vram = 3.28 GiB`, `graph_hits = 12/12`.
- Stage 2 `Mix9sVQ`: `loss_rel = 1.93e-4`, `pol_cos = 0.999698`, 5-step `weight_rel_l2 = 1.98e-6`, `ema_rel_l2 = 1.06e-8`, `peak_vram = 7.63 GiB`, `graph_hits = 12/12`.

This configuration is now enforced by [`training/models/mix9/preflight.py`](../training/models/mix9/preflight.py) and gated by `python -m training.models.mix9 verify-parity`.

## Results on 2026-12-16 (Historical `BS=1024` LineTable Micro-Study)

The baseline already reuses line shapes. In each 512-step run, discard the
first 64 steps and take the median of seven subsequent 64-step windows.
Use the same S1 EMA, dataset and schedule. Process order was graph only,
graph plus fusion, then baseline. The samples come from one run per cell.

| Environment | Line table only | With graph | With graph and fusion | Combined vs baseline |
|---|---:|---:|---:|---:|
| RTX 5090, torch 2.7.0+cu128 | 17.24 it/s | 25.30 it/s | 25.26 it/s | +46.5% |
| RTX 5090 D v2, torch 2.14.0+cu130 | 48.05 it/s | 44.45 it/s | 57.91 it/s | +20.5% |

Treat the 5090 result as a tie between graph modes. Different CPUs, drivers,
PyTorch and CUDA versions prevent a GPU-only interpretation. The shorter
160-step profile (median of three pre-trace windows) also tested fusion alone.

| Environment | Table | Fusion only | Graph only | Both |
|---|---:|---:|---:|---:|
| RTX 5090 | 17.53 | 16.71 | 25.16 | 27.46 |
| RTX 5090 D v2 | 31.86 | 39.81 | 45.69 | 47.92 |

The 5090 D v2 baseline varied substantially across runs. Avoid projecting
these ratios onto a full training job. At the mapping level, compared with
the unfused table, the combined version took 7.38 vs 20.59 ms on 5090 and
6.73 vs 12.09 ms on 5090 D v2 (32 alternating pairs, four batches).
Forward outputs matched exactly on those inputs. With graph padding, the
largest relative L2 gradient deviation was 0.216% and 0.240% respectively.
Fusion without graph padding matched both forward and gradients in these
checks. No convergence or Elo equivalence is claimed.

## Mechanism

Line codes at lengths 3, 5, 7, 9 and 11 define the left, center and right
dependencies of each direction. Cache only these indices. Evaluate short
contexts once per tower on each step and evaluate the final layer on the
batch's distinct 11-cell codes. Repeated sites send gradients to shared rows.

* `MOMOKU_FUSE_LINES=1` gathers the three taps with masked zero padding in
  Triton. The reverse kernel combines conversion and FP32 atomic gradient
  accumulation. Floating-point summation order can vary.
* `MOMOKU_GRAPH_LINES=1` captures forward and backward for each tower. Unique
  codes are computed outside capture, padded to 65,536 entries and supplied
  afresh on replay. Unused rows have no corresponding inverse references.
  Oversized, partial, non-BF16 and evaluation batches use the ordinary table.
  Only the table is captured. Do not assume DDP support or constant benefits
  when splitting a global batch across ranks.

## Reproduce

Use the [Mix9 setup instructions](../training/models/mix9/README.md) to prepare
an isolated trainer with the dependencies and compiled extensions. Run from the infra root.
Use the standard S1 config and final EMA checkpoint. Reserve the GPU through
the host scheduler when applicable.

```bash
export PYTHONPATH="$PWD:$TRAINER"
PY="$TRAINER/.venv/bin/python"
CUDA_VISIBLE_DEVICES=-1 "$PY" tests/verify_line_table.py
"$PY" -m training.models.mix9.bench_fused --data "$DATA" --ema "$EMA" --graph --out graph-fused.json
"$PY" -m training.models.mix9.bench_fused --data "$DATA" --ema "$EMA" --graph --no-fused --out graph-only.json
"$PY" -m training.models.mix9.bench_fused --data "$DATA" --ema "$EMA" --out fused-only.json
for mode in 00 01 10 11; do
  MOMOKU_GRAPH_LINES=${mode:0:1} MOMOKU_FUSE_LINES=${mode:1:1} \
    "$PY" training/scripts/profile_mix9.py --trainer "$TRAINER" --config "$S1" \
      --ema "$EMA" --out "$RUN/profile-$mode"
done
```

For the longer repeat use the same profile config generator, set iterations,
validation and checkpoint intervals to 512, logging and display intervals
to 64, and `profiler_args: {timing: true}` without trace capture. The original
S1 EMA SHA-256 is `6da29fa3b268c31f135e3fa8b2411381204159a0fad0e27dfeecc01c298708d5`.
