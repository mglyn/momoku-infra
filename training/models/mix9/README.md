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

## End-to-End GPU Numerical Parity Gate (`verify-parity`)

Before training after any change to `line_table.py`, `fused_lines.py`, or
`patches/trainer-line-table.patch`, run the 30-second GPU parity gate:

```bash
"$PY" -m training.models.mix9 verify-parity --trainer "$TRAINER" --profile 5090 --data "$DATA"
```

It validates Triton ops (`atol=0` forward) and runs 5 consecutive `BS=4096`
optimizer+EMA steps for both Stage 1 (`Mix9sNet` vs unmodified dense 2D
`Mapping`) and Stage 2 (`Mix9sVQ` vs eager KeOps), then writes a code-fingerprinted
stamp to `$TRAINER/.mix9_parity_ok.json`. Pass `--require-parity` (or
`MOMOKU_REQUIRE_PARITY=1`) to `train` to hard-block runs whenever the stamp is
missing or stale.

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

## Prepare a clean trainer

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

On WSL2, include `/usr/lib/wsl/lib` in `LD_LIBRARY_PATH` and `LIBRARY_PATH`.

## Train and export

Data roots may use either the v7 layout (`mcts_v5`, `mcts_inc`, `ab_w1`, `ab_w2`
+ `vdata_mcts`, `vdata_ab`), a simple `train/` + `val/` layout, or explicit
`--train-dirs` / `--val-dirs`.

```bash
export DATA=/path/to/dataset
export RUN="$HOME/momoku-runs"

# Dedicated RTX 5090 (32 GiB, PyTorch 2.7 / CUDA 12.8)
"$PY" -m training.models.mix9 train --trainer "$TRAINER" --data "$DATA" \
    --output "$RUN/5090-full" --profile 5090 --mode full

# Shared RTX 5090 D v2 (24 GiB, canhazgpu, PyTorch 2.14 / CUDA 13.0)
gpu run -g 1 -n mix9-full -- "$PY" -m training.models.mix9 train \
    --trainer "$TRAINER" --data "$DATA" --output "$RUN/dv2-full" \
    --profile 5090dv2 --mode full
```

| Profile | GPU & VRAM | LineTable | Inductor Mode | VQ Backend | Host Cache (`decoded_cache_bytes`) |
|---|---|---|---|---|---|
| `5090` | RTX 5090 (32 GiB) | `graph-fused` (`dchw + graph`) | `reduce-overhead` | `keops` | `36GiB` (`48GiB` budget, 8 workers) |
| `5090dv2` | RTX 5090 D v2 (24 GiB) | `graph-fused` (`dchw + graph`) | `reduce-overhead` | `triton` | `9GiB` (`20GiB` budget, 6 workers) |

| Mode (`BS=4096`) | S1 steps | S2 steps | Sample exposure | Purpose |
|---|---:|---:|---:|---|
| `pilot` (default) | 128 | 64 | 0.52M / 0.26M | Fast end-to-end smoke test (EMA handoff + export) |
| `screen` | 8,192 | 3,072 | 33.55M / 12.58M | Matched short-compute A/B screening (~12 min on 5090) |
| `full` | 48,000 | 14,000 | 196.61M / 57.34M | Full `v7`-exposure production training (~68 min on 5090) |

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
