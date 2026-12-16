# Mix9s directional line reuse, Triton and CUDA Graphs

This opt-in training experiment targets the standard 15×15 basicns mapping.
It does not change the exported engine format. Keep the original trainer for
official controls. These tests cover single-GPU S1, BF16, global batch 1024.

## Results on 2026-12-16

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

Use an isolated trainer at `3aaf991663bd415fae10618588acf6eead7e35de`, with
its Python packages and compiled dataset extensions. Run from the infra root.
Use the standard S1 config and final EMA checkpoint. Reserve the GPU through
the host scheduler when applicable.

```bash
git -C "$TRAINER" apply --ignore-whitespace "$PWD/patches/trainer-line-table.patch"
cp training/scripts/{line_table,fused_lines}.py "$TRAINER/"
export PYTHONPATH="$TRAINER"
PY="$TRAINER/.venv/bin/python"
CUDA_VISIBLE_DEVICES=-1 "$PY" tests/verify_line_table.py
"$PY" training/scripts/bench_fused.py --data "$DATA" --ema "$EMA" --graph --out graph-fused.json
"$PY" training/scripts/bench_fused.py --data "$DATA" --ema "$EMA" --graph --no-fused --out graph-only.json
"$PY" training/scripts/bench_fused.py --data "$DATA" --ema "$EMA" --out fused-only.json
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
