# momoku-infra

Reproducible data-generation, NNUE training, data-cleaning, and evaluation infrastructure for [Momoku](https://github.com/mglyn/momoku) (15×15 Freestyle Gomoku).

This repository maintains the **full native Mix9/Mix9sVQ trainer (`training/trainer/`)**, optimized Triton/CUDA-Graph operators, configs, data-cleaning/eval tools, and engineering records—never datasets, checkpoints, or private machine credentials.

## Quickstart (Agent & Contributor Guide)

See **[`AGENTS.md`](AGENTS.md)** for the single-page end-to-end guide (**Env Setup → KataGomo Datagen → Mix9s/Mix9sVQ Training & Export**), or run the unified CLI [`scripts/pipeline.sh`](scripts/pipeline.sh):

```bash
# 1. Unified environment (Python 3.12 + torch==2.14.0+cu132 + triton 3.8.0, zero pykeops)
bash scripts/pipeline.sh env
bash scripts/pipeline.sh doctor

# 2. KataGomo SM120 build, selfplay datagen, and cleaning/audit
bash scripts/pipeline.sh katagomo-build sm_120a
bash scripts/pipeline.sh selfplay
bash scripts/pipeline.sh clean <raw_npz_dir> <clean_out_dir> --source-stage raw_mcts

# 3. GPU parity gate & two-stage Mix9s -> Mix9sVQ training -> model.bin.lz4
bash scripts/pipeline.sh parity <5090|5090dv2>
bash scripts/pipeline.sh train <5090|5090dv2> <data_dir> <output_dir> full
```

## Optimized model training

Start with [Mix9s and Mix9sVQ on RTX 5090 / 5090 D v2](training/models/mix9/README.md).
The package includes the unified `torch==2.14.0+cu132` stack, line-table forward pass, Triton backward reduction,
chunked Triton VQ (zero PyKeOps), two-stage training, EMA validation and binary export.
See the [benchmarks](docs/LINE_FUSION.md) and [model development guide](training/models/README.md).

## Pipeline Overview

```
FlashKataGomo MCTS Selfplay (SM120 RTX 5090 / 5090 D v2)
        │  raw KataGomo .npz (400v/100v, calibrated Gold Superset openings)
        ▼
Offline MCTS Cleaning & Audit (katagomo/scripts/audit_npz.py, clean_npz.py)
        │  D4 canonical dedup · draw cap (≤35%) · MCTS soft value (td_level=4) · policy tail pruning
        │
        │   ┌─── Momoku Alpha-Beta Selfplay (datagen/momoku_ab_datagen.py, 50k nodes, 32C EPYC AVX512VNNI)
        │   ▼
        │   8-Symmetry b24 Teacher Labeling (evalraw / KataGomo analysis on RTX 5090 / 5090 D v2)
        │       pure 0-search 8-sym b24 teacher value + policy (70% AB + 30% MCTS distribution)
        ▼
Two-Stage NNUE Training (python -m training.models.mix9 train, RTX 5090 / 5090 D v2 only, BS=4096 + fused + reduce-overhead)
        │  Fail-fast preflight (GPU/VRAM/MemFree/anti-bubble) ──► S1 Mix9s (48k) ──► S2 Mix9sVQ (14k) ──► export.py bin-lz4
        ▼
3-Tier Evaluation Funnel (eval/nnue_bench.py + Momoku verify-games)
        │  L1: Search-independent Oracle benchmark (1,600 pos @ 1,600v, zero noise, 8-sym)
        │  L2: Clock STC 10+0.1 on stc_tune_256.json
        │  L3: After STC acceptance, clock LTC 60+0.6 on held-out ltc_validate_256.json
```

## Measurements

[GPU benchmarks](docs/LINE_FUSION.md) compare training kernels and full steps.
The [experiment ledger](docs/EXPERIMENTS.md) records historical v1–v9 measurements,
the Oracle rebuild and audited match outcomes. Early fixed-time and fixed-node
runs are historical references. Current release decisions use real clocks.

## Directory Layout

- `AGENTS.md`: Agent-oriented end-to-end guide (unified `torch==2.14.0+cu132` setup → KataGomo datagen → Mix9 training & export).
- `scripts/`:
  - `setup_env.sh`: Isolated `Python 3.12 + torch==2.14.0+cu132 + triton 3.8.0` installer (aligned with `vLLM main`, zero `pykeops` required) + C++ extension builder.
  - `pipeline.sh`: Single-entry CLI dispatching `env`, `doctor`, `katagomo-build`, `selfplay`, `clean`, `parity`, and `train`.
- `docs/`
  - [`GPU_OPT_PLAYBOOK.md`](docs/GPU_OPT_PLAYBOOK.md): Reusable RTX 5090 / 5090 D v2 `nsys` profiling, CUDA Graph, Triton fusion, and numerical parity playbook for Mix9/Mix10/future architectures.
  - [`PITFALLS.md`](docs/PITFALLS.md): Verified hardware, CUDA, PyKeOps, VQ trainer, cross-paradigm data-label, and ops pitfalls.
  - [`BENCHMARKS.md`](docs/BENCHMARKS.md): FlashKataGomo SM 12.0 (RTX 5090 / RTX 5090 D v2) throughput and quantization accuracy records.
  - [`EXPERIMENTS.md`](docs/EXPERIMENTS.md): NNUE recipes, historical experiments, Oracle scores and audited STC/LTC decisions.
- `datagen/`
  - `momoku_ab_datagen.py`: Multi-worker persistent-UCI Momoku Alpha-Beta selfplay generator with KataGomo SGF openings, top-K perturbation, and tightened early-draw cutoffs.
  - `relabel_ab_to_npz.py`: Multi-GPU KataGomo `analysis` relabeler with D4 dedup, held-out opening exclusion, calibrated AB+MCTS value fusion, and adaptive MCTS+raw-NN policy fusion.
  - `unify_dataset.py`: Two-pass hash-partitioned unified dataset cleaning & harmonization pipeline (`mcts`, `ab_fast`, `ab_legacy_relabel`, `preblended`) with symmetry-aligned D4 dedup, exact-mate priority merging, held-out opening book leakage exclusion, long-draw tail filtering, and `manifest.json` audit reporting.
- `patches/`
  - `katagomo-sm120-fastcuda.patch`: FlashKataGomo SM 12.0 `int8` + 170-SM `microB=85` wave-alignment + kernel optimizations (base: `hzyhhzy/KataGomo@4f4b7dad`). All Mix9/Mix9sVQ trainer changes live directly in `training/trainer/` with zero trainer patches.
- `katagomo/`
  - `setup_katagomo.sh`: Clone pinned `KataGomo`, apply SM 12.0 FASTCUDA & streaming `evalraw` patches, and build for `sm_120a`.
  - `configs/`: Tuned Freestyle 15×15 selfplay configs for SM 12.0 (RTX 5090 / 5090 D v2; both baseline and low-draw high-diversity v2).
  - `scripts/`: `run_selfplay.sh`, `run_selfplay_canhazgpu.sh`, `audit_npz.py`, `clean_npz.py`, `calibrate_gptq_nvfp4.py`.
- `training/`
  - `trainer/`: Native maintained Mix9/Mix9sVQ trainer (forked from `dotb1ue/pytorch-nnue-trainer@3aaf991`, with LineTable unique-line VQ/rotate, chunked Triton VQ `>65k`, `gather_mean4_chw`, and VQ `kmeans_init` metric schema promotion integrated directly).
  - `models/`: Per-model entry points (`python -m training.models.mix9`) and optimized forward/backward Triton/CUDA-Graph operators.
  - `configs/`: `mix9s_f15_stage1.yaml`, `mix9svq_f15_stage2.yaml` (using `value_td_level: 4` MCTS soft value).
  - `scripts/`: `train_mix9svq.sh` (Stage 1 → Stage 2 → `.bin.lz4` export).
- `eval/`
  - `build_oracle_bench.py`: Construct a frozen stratified Freestyle 15×15 benchmark set and label it with high-visit zero-noise KataGomo Oracle.
  - `nnue_bench.py`: Search-independent L1 evaluator that scores any `.bin.lz4` weight directly through Momoku's `eval` + `policy` UCI commands (Value KL/MSE/AUC/Calibration + Policy KL/Top-K/Only-Move Recall/Entropy).

## Upstream Credits & Licenses

- Selfplay engine: [`hzyhhzy/KataGomo`](https://github.com/hzyhhzy/KataGomo) (MIT)
- NNUE trainer & serializer: [`dotb1ue/pytorch-nnue-trainer`](https://github.com/dotb1ue/pytorch-nnue-trainer) (GPL-3.0)
- Target C++ engine: [`mglyn/momoku`](https://github.com/mglyn/momoku) (GPL-3.0)
