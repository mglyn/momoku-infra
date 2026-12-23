# momoku-infra

Reproducible data-generation, teacher-labeling, audited dataset-building, NNUE training, and evaluation infrastructure for [Momoku](https://github.com/mglyn/momoku) (15×15 Freestyle Gomoku).

This repository maintains the **full native Mix9/Mix9sVQ trainer (`training/trainer/`)**, Full-Step CUDA Graph + Triton/Flash-VQ operators, KataGomo SM 12.0 patches, standalone dataset builder/auditor, configs, and engineering records — never datasets, checkpoints, or private machine credentials.

Every pipeline stage is an **independent script with its verified best defaults baked directly into code and config** (single source of truth). Run single-variable ablations by overriding one CLI flag or config field at a time, and promote verified winners into defaults via PR.

## Quickstart

See **[`AGENTS.md`](AGENTS.md)** for the complete stage-by-stage guide (including reusable AutoDL/cloud container image setup and `canhazgpu` usage), or invoke stages through [`scripts/pipeline.sh`](scripts/pipeline.sh):

```bash
# Stage 0: Isolated environment (Python 3.12 + torch==2.14.0+cu132 + triton 3.8.0, zero pykeops)
bash scripts/pipeline.sh env
bash scripts/pipeline.sh doctor

# Stage 1–2: Independent selfplay datagen (GPU for MCTS; CPU host(s) for Alpha-Beta)
bash scripts/pipeline.sh katagomo-build sm_120a
KATAGO_BIN=... STARTPOSES_DIR=... MODELS_DIR=... OUTPUT_DIR=... bash scripts/pipeline.sh selfplay
bash scripts/pipeline.sh ab-datagen --engine ... --openings-dir ... --official-weight ... --output-dir ...

# Stage 3: 8-symmetry b24 streaming teacher labeling on GPU (natively reads MCTS .npz and AB .jsonl.gz)
bash scripts/pipeline.sh label-stream --katago ... --model ... --in-dir <mcts_tdata> --out-dir <teacher_mcts>
bash scripts/pipeline.sh label-stream --katago ... --model ... --in-dir <ab_raw_dir> --out-dir <teacher_ab>

# Stage 4: Standalone audited dataset build + reload-from-disk SHA-256 / zero-leakage audit
bash scripts/pipeline.sh build-dataset --config build_config.yaml
bash scripts/pipeline.sh audit-dataset --dir <dataset_dir> --exclude-json <books...> --exclude-jsonl <oracle>

# Stage 5: GPU numerical parity gate & two-stage Mix9s -> Mix9sVQ training -> model.bin.lz4
bash scripts/pipeline.sh parity <5090|5090dv2>
bash scripts/pipeline.sh train <5090|5090dv2> <dataset_dir> <output_dir> full \
  --val-dirs <vdata_mcts> <vdata_ab> --require-dataset-audit
```

## Optimized Model Training

Start with [Mix9s and Mix9sVQ on RTX 5090 / 5090 D v2](training/models/mix9/README.md).
The package combines the unified `torch==2.14.0+cu132` stack, **Full-Step CUDA Graph** (`FullStepGraphRunner`), GPU Triton `line_encoding`, fused `LineTable` forward/backward kernels, SM80+ `Flash-VQ` (with chunked Triton VQ fallback; zero PyKeOps), fail-fast preflight & dataset-audit gates, two-stage EMA handoff, and `.bin.lz4` export (`~175 it/s` Stage 1 @ `BS=2048` and `~47 it/s` Stage 2 @ `BS=8192` on 1× RTX 5090, `~52 min` full run).
See the [benchmarks](docs/LINE_FUSION.md) and [model development guide](training/models/README.md).

## Pipeline Overview

```text
FlashKataGomo MCTS Selfplay (GPU: RTX 5090 / 5090 D v2)
        │  raw KataGomo .npz (400v/100v, cheapSearchProb=0.75, 110-ply, earlyDraw=0.85/4/0.92, 50% SGF + 50% policy-init)
        │
        │   ┌─── Momoku Alpha-Beta Selfplay (CPU cluster/host: datagen/momoku_ab_datagen.py)
        │   │    compact .jsonl.gz shards (50k nodes, 150-ply, perturb=0.10 ply<28)
        ▼   ▼
8-Symmetry b24 Streaming Teacher Labeling (GPU: label_teacher_stream.py ~32k evals/s)
        │  persistent katago evalraw -stdio (natively reads MCTS .npz and AB .jsonl.gz, 100% hit rate)
        ▼
Standalone Audited Dataset Builder (datagen/build_dataset.py)
        │  50% MCTS + 50% AB · NO global hard D4 dedup · uniform soft KD (kd_alpha=0.75)
        │  dynamic AB value lambda + WinrateModel(T=200) · ply<55: 89% / ply>=55: 11%
        │  opt-in 8-sym holdout exclusion · reload-from-disk audit.json (SHA-256 + invariants)
        ▼
Two-Stage Mix9s -> Mix9sVQ Training (python -m training.models.mix9 train, RTX 5090 / 5090 D v2)
        │  Fail-fast preflight + parity & dataset-audit gates
        │  S1 Mix9s (BS=2048, 400k, lr=1e-3 step, ema=0.9999)
        │  ──► S2 Mix9sVQ (BS=8192, 40k, lr=1e-3 step, ema=0.9999, vq_ema=0.995, rot=false)
        │  ──► export.py model.bin.lz4 (+ model.sha256)
        ▼
3-Tier Evaluation Funnel (eval/model_checkup.py + Momoku verify-games)
        │  Track 1: Weight anatomy + search-independent Oracle Value/Policy X-Ray + 3-Gap slices
        │  Track 2: Double Real-Clock 20+0.2 (500g White-Box + 500g Default master, pinned git_rev)
        │  Release gates: Clock STC 10+0.1 (stc_tune_256.json) -> Held-out LTC 60+0.6 (ltc_validate_256.json)
```

## Measurements

[GPU benchmarks](docs/LINE_FUSION.md) compare training kernels and full steps.
The [experiment ledger](docs/EXPERIMENTS.md) records historical v1–v9 measurements,
the Oracle rebuild, and audited match outcomes. Early fixed-time and fixed-node
runs are historical references; current release decisions use real game clocks.

## Directory Layout

- `AGENTS.md`: End-to-end stage-by-stage guide (Env / reusable cloud image → MCTS & AB datagen → Teacher labeling → Audited dataset build → Mix9 training & export).
- `scripts/`:
  - `setup_env.sh`: Isolated `Python 3.12 + torch==2.14.0+cu132 + triton 3.8.0` installer (aligned with `vLLM main`, zero `pykeops` required) + C++ extension builder.
  - `pipeline.sh`: Thin single-entry dispatcher for `env`, `doctor`, `katagomo-build`, `selfplay`, `ab-datagen`, `label-stream`, `relabel-ab`, `build-dataset`, `audit-dataset`, `profile-dataset`, `profile-diff`, `profile-check`, `profile-report`, `parity`, `train`, `checkup-model`, `compare-models`, and `model-report` (plus legacy `clean` / `unify`).
- `docs/`:
  - [`GPU_OPT_PLAYBOOK.md`](docs/GPU_OPT_PLAYBOOK.md): Reusable RTX 5090 / 5090 D v2 `nsys` profiling, CUDA Graph, Triton fusion, and numerical parity playbook.
  - [`PITFALLS.md`](docs/PITFALLS.md): Verified hardware, CUDA, PyKeOps, VQ trainer, cross-paradigm data-label, and ops pitfalls.
  - [`BENCHMARKS.md`](docs/BENCHMARKS.md): FlashKataGomo SM 12.0 (RTX 5090 / RTX 5090 D v2) throughput and quantization accuracy records.
  - [`EXPERIMENTS.md`](docs/EXPERIMENTS.md): NNUE recipes, historical experiments, Oracle scores, and audited match decisions.
- `datagen/`:
  - `momoku_ab_datagen.py`: Multi-worker persistent-UCI Momoku Alpha-Beta selfplay generator (`.jsonl.gz`, verified defaults `50k` nodes / `150-ply`).
  - `label_teacher_stream.py`: Persistent streaming `katago evalraw -stdio` 8-symmetry `b24` teacher labeler natively reading both MCTS `.npz` and AB `.jsonl.gz` shards (`~32k evals/s` on 1× RTX 5090).
  - `relabel_ab_to_npz.py`: Optional/legacy multi-GPU KataGomo `analysis` converter for AB `.jsonl.gz` → `.npz`.
  - `build_dataset.py`: Standalone audited dataset builder & reload-from-disk auditor (50/50 MCTS+AB, no global hard D4 dedup, uniform soft KD, dynamic AB value lambda, 8-sym holdout exclusion, SHA-256 `audit.json`).
  - `dataset_profile.py`: 12-ply-band dataset telemetry profiler, diff/drift checker, YAML contract gate (`datagen/contracts/mix9_freestyle_gold.yaml`), and offline HTML report generator.
  - `unify_dataset.py`: Legacy D4-dedup harmonizer kept for reference/reproducibility.
- `patches/`:
  - `katagomo-sm120-fastcuda.patch`: FlashKataGomo SM 12.0 `int8` + 170-SM `microB=85` wave-alignment + streaming `evalraw` optimizations (base: `hzyhhzy/KataGomo@4f4b7dad`). All Mix9/Mix9sVQ trainer changes live directly in `training/trainer/` with zero trainer patches.
- `katagomo/`:
  - `setup_katagomo.sh`: Clone pinned `KataGomo`, apply SM 12.0 FASTCUDA & streaming `evalraw` patches, and compile `katago` for `sm_120a`.
  - `configs/`: Tuned Freestyle 15×15 selfplay configs for SM 12.0 (RTX 5090 / 5090 D v2).
  - `scripts/`: `run_selfplay.sh`, `run_selfplay_canhazgpu.sh`, `build_balanced_swap1_pool.py`, `audit_npz.py`, `clean_npz.py`, `calibrate_gptq_nvfp4.py`.
- `training/`:
  - `trainer/`: Native maintained Mix9/Mix9sVQ trainer (forked from `dotb1ue/pytorch-nnue-trainer@3aaf991`, with `FullStepGraphRunner`, GPU-resident `GpuKatagoTensorDataset`, LineTable unique-line VQ/rotate, SM80+ `Flash-VQ` + chunked Triton VQ `>65k`, and `gather_mean4_board` integrated directly).
  - `models/`: Per-model entry points (`python -m training.models.mix9`), preflight/audit/parity guardrails, and optimized Triton/CUDA-Graph operators.
  - `configs/`: Base templates `mix9s_f15_stage1.yaml` and `mix9svq_f15_stage2.yaml` (`value_td_level: 4`).
  - `scripts/`: `train_mix9svq.sh` (preflight → Stage 1 → verified S1 EMA handoff → Stage 2 → `.bin.lz4` export).
- `eval/`:
  - `build_oracle_bench.py`: Construct a frozen stratified Freestyle 15×15 benchmark set labeled with high-visit zero-noise KataGomo Oracle (validated via `eval/oracle_audit.py`).
  - `model_checkup.py`: Standardized two-track Mix9sVQ checkup suite — Track 1 static `.bin.lz4` weight anatomy, 1,600v Oracle Value/Policy X-Ray, and 3-Gap diagnostic slices; Track 2 Double Real-Clock `20+0.2` arena (White-Box + Default `--arena-no-whitebox`), affine policy calibration (`calibrate`), contract gate (`eval/contracts/mix9_model_checkup.yaml`), and offline HTML comparison reports.

## Upstream Credits & Licenses

- Selfplay engine: [`hzyhhzy/KataGomo`](https://github.com/hzyhhzy/KataGomo) (MIT)
- NNUE trainer & serializer: [`dotb1ue/pytorch-nnue-trainer`](https://github.com/dotb1ue/pytorch-nnue-trainer) (GPL-3.0)
- Target C++ engine: [`mglyn/momoku`](https://github.com/mglyn/momoku) (GPL-3.0)
