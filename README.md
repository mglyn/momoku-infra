# momoku-infra

Reproducible data-generation, NNUE training, data-cleaning, and evaluation infrastructure for [Momoku](https://github.com/mglyn/momoku) (15×15 Freestyle Gomoku).

This repository intentionally contains **only our patches, configs, cleaning/eval tools, and engineering records**—never vendored upstream source trees, datasets, checkpoints, or private machine credentials.

## Pipeline Overview

```
FlashKataGomo Selfplay (SM120 5090D v2 / SM80 A100)
        │  raw KataGomo .npz (400v/100v)
        ▼
Offline Data Cleaning & Audit (katagomo/scripts/audit_npz.py, clean_npz.py)
        │  D4 canonical dedup · draw rebalancing · MCTS soft value (td_level=4) · policy tail pruning
        ▼
Two-Stage NNUE Training (training/scripts/train_mix9svq.sh)
        │  Stage 1: Mix9s (continuous) ──► Stage 2: Mix9sVQ (65,536 codebook) ──► export.py bin-lz4
        ▼
3-Tier Evaluation Funnel (eval/nnue_bench.py)
        │  L1: Search-independent Oracle benchmark (.bin.lz4 via Momoku eval+policy)
        │  L2: Momoku fixed-node / movetime Value & Policy 2x2 ablation
        │  L3: Momoku SPRT + NNUE interface param recalibration
```

## Directory Layout

- `docs/`
  - [`PITFALLS.md`](docs/PITFALLS.md): Verified hardware, CUDA, PyKeOps, VQ trainer, data-label, and ops pitfalls.
  - [`BENCHMARKS.md`](docs/BENCHMARKS.md): FlashKataGomo SM 12.0 (RTX 5090D v2) & SM 8.0 (2× A100) throughput and quantization accuracy records.
  - [`EXPERIMENTS.md`](docs/EXPERIMENTS.md): Versioned NNUE training ledger (losses, codebook utilization, L1 Oracle & L2 Elo ablations).
- `patches/`
  - `katagomo-sm120-fastcuda.patch`: FlashKataGomo SM 12.0 `int8` + 170-SM `microB=85` wave-alignment + kernel optimizations (base: `hzyhhzy/KataGomo@4f4b7dad`).
  - `katagomo-sm80-a100.patch`: A100 SM 8.0 guard (`__CUDA_ARCH__ >= 890`) + 108-SM `microB=54` wave alignment.
  - `trainer-vq-kmeans-schema.patch`: Fix `dotb1ue/pytorch-nnue-trainer@3aaf991` `metric schema changed` crash on VQ `kmeans_init` completion.
- `katagomo/`
  - `setup_katagomo.sh`: Clone pinned `KataGomo`, apply patches, build `FASTCUDA` for `sm_120a` or `sm_80`.
  - `configs/`: Tuned Freestyle 15×15 selfplay configs for 5090D v2 and 2× A100 (both baseline and low-draw high-diversity v2).
  - `scripts/`: `run_selfplay.sh`, `run_selfplay_canhazgpu.sh`, `audit_npz.py`, `clean_npz.py`, `calibrate_gptq_nvfp4.py`.
- `training/`
  - `setup_trainer.sh`: Clone pinned `pytorch-nnue-trainer`, apply patch, install deps, build C++ extensions.
  - `configs/`: `mix9s_f15_stage1.yaml`, `mix9svq_f15_stage2.yaml` (using `value_td_level: 4` MCTS soft value).
  - `scripts/`: `train_mix9svq.sh` (Stage 1 → Stage 2 → `.bin.lz4` export).
- `eval/`
  - `build_oracle_bench.py`: Construct a frozen stratified Freestyle 15×15 benchmark set and label it with high-visit zero-noise KataGomo Oracle.
  - `nnue_bench.py`: Search-independent L1 evaluator that scores any `.bin.lz4` weight directly through Momoku's `eval` + `policy` UCI commands (Value KL/MSE/AUC/Calibration + Policy KL/Top-K/Only-Move Recall/Entropy).

## Upstream Credits & Licenses

- Selfplay engine: [`hzyhhzy/KataGomo`](https://github.com/hzyhhzy/KataGomo) (MIT)
- NNUE trainer & serializer: [`dotb1ue/pytorch-nnue-trainer`](https://github.com/dotb1ue/pytorch-nnue-trainer) (GPL-3.0)
- Target C++ engine: [`mglyn/momoku`](https://github.com/mglyn/momoku) (GPL-3.0)
