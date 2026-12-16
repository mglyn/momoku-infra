# Mix9s → Mix9sVQ · 15×15 Freestyle

This package supplies the optimized directional tower for both training stages.
The pinned trainer supplies the policy and value heads, losses, PyTorch
autograd, VQ, optimizer and serializer. The adapter reuses the original model
parameters and the existing Mix9sVQ engine layout. Designed for Linux or WSL2,
one visible CUDA GPU per run, global batch 1024.

For quick experiments on the exported v7 incumbent, see the
[fixed-feature training and head isolation checks](../../../docs/MIX9_FIXED.md).

## Prepare a clean trainer

Use a Python 3.12 environment with a CUDA build of PyTorch and matching
Triton. Check CUDA availability, a C++ compiler and the CUDA toolkit first.
The setup uses its own checkout. Avoid stacking the older hard-D4 or reversal
pooling experiments on top of this adapter.

```bash
# Start in the momoku-infra root. Use a new path outside this repository.
export TRAINER="$HOME/momoku-trainer-mix9"
git clone https://github.com/dotb1ue/pytorch-nnue-trainer.git "$TRAINER"
git -C "$TRAINER" checkout --detach 3aaf991663bd415fae10618588acf6eead7e35de
python -m venv --system-site-packages "$TRAINER/.venv"
PY="$TRAINER/.venv/bin/python"
"$PY" -m pip install pybind11 numpy accelerate configargparse pyyaml tqdm tensorboard lz4 pykeops
"$PY" -m training.models.mix9 prepare --trainer "$TRAINER"
(cd "$TRAINER" && "$PY" setup.py build_ext --inplace)
CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD:$TRAINER" "$PY" tests/verify_line_table.py
```

The prepare command applies the VQ initialization metric fix and the
[training adapter](../../../patches/trainer-line-table.patch) to the pinned revision.
It can be repeated. Point `CUDA_HOME` at your CUDA toolkit if necessary.
On WSL2, include `/usr/lib/wsl/lib` in `LD_LIBRARY_PATH` and `LIBRARY_PATH`.

## Train and export

Use your own v7-format data root with training shards under `mcts_v5`,
`mcts_inc`, `ab_w1`, `ab_w2`, and validation shards under `vdata_mcts`,
`vdata_ab`. Each directory must contain NPZ files. Use an unused run
directory on local storage. The examples start a pilot only.

```bash
export DATA=/path/to/blended_v7
export RUN="$HOME/momoku-runs"
# Dedicated RTX 5090, PyTorch 2.7 / CUDA 12.8
"$PY" -m training.models.mix9 train --trainer "$TRAINER" --data "$DATA" \
    --output "$RUN/5090-pilot" --profile 5090 --mode pilot

# Shared RTX 5090 D v2 with canhazgpu, PyTorch 2.14 / CUDA 13.0
gpu run -g 1 -n mix9-pilot -- "$PY" -m training.models.mix9 train \
    --trainer "$TRAINER" --data "$DATA" --output "$RUN/dv2-pilot" \
    --profile 5090dv2 --mode pilot
```

| Profile | Mapping forward and backward | VQ nearest-neighbor backend |
|---|---|---|
| `5090` | `graph` | KeOps, avoids the observed SM120 Triton compilation failure on the older stack |
| `5090dv2` | `graph-fused` | Trainer's accelerated Triton search with FP32 refinement |

These are environment presets. Use `--backend table|fused|graph|graph-fused`
and `--vq keops|triton` to isolate a change. Both stages use the selected
mapping. Benchmark after changing PyTorch or drivers. For two independent
GPU runs use distinct CUDA device assignments and distinct run directories.
Graph capture in a synchronized multi-GPU job remains unvalidated.

Both hardware environments completed S1 timing runs. Both presets then ran
the complete pilot on the 5090 D v2, including validation on 182,490 rows,
EMA handoff and export. Momoku `1c1bb84` loaded both files with its AVX2
backend. The smoke test does not establish full-run convergence or playing strength.

| Mode | S1 steps | S2 steps | Purpose |
|---|---:|---:|---|
| `pilot` (default) | 512 | 256 | Validate training, EMA handoff and export |
| `screen` | 4,096 | 1,024 | Compare short schedules with the same EMA settings |
| `full` | 192,000 | 56,000 | Matched sample exposure to v7 |

The run directory contains `recipe.json`, `stage1.yaml`, `stage2.yaml`,
`mix9s/`, `mix9svq/`, `model.bin.lz4` and `model.sha256`. To resume, repeat
the same command with `--resume` and unchanged input files. The launcher
rejects mismatched configurations and completed outputs. Keep the weights
outside the repository. Verify the checksum and the target engine independently.

```bash
OUT="$RUN/dv2-pilot"
(cd "$OUT" && sha256sum -c model.sha256)
"$ENGINE" bench --depth 3 --nnue "$OUT/model.bin.lz4"
```

## Implementation

* [line_table.py](line_table.py) derives shorter contexts, reuses features,
  and replays fixed-capacity graphs with fresh per-batch line IDs.
* [fused_lines.py](fused_lines.py) implements the masked forward gather and
  FP32 gradient scatter. PyTorch differentiates the linear and SiLU operations.
* [bench_fused.py](bench_fused.py) tests both passes and alternates timings.
  [Benchmark results and reproduction](../../../docs/LINE_FUSION.md) distinguish
  the Mapping microbenchmark from the full S1 step.
* [train_mix9svq.sh](../../scripts/train_mix9svq.sh) checks the final EMA,
  passes S1 into S2 and runs the upstream binary exporter. The exporter uses
  the original mapping to generate every line, independent of graph capture.
