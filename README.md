# momoku-infra

Reproducible data-generation, NNUE training, data-cleaning, and evaluation infrastructure for [Momoku](https://github.com/mglyn/momoku) (15×15 Freestyle Gomoku).

This repository intentionally contains **only our patches, configs, cleaning/eval tools, and engineering records**—never vendored upstream source trees, datasets, checkpoints, or private machine credentials.

## Pipeline Overview

```
FlashKataGomo MCTS Selfplay (SM120 5090D v2 / SM80 A100)
        │  raw KataGomo .npz (400v/100v, calibrated Gold Superset openings)
        ▼
Offline MCTS Cleaning & Audit (katagomo/scripts/audit_npz.py, clean_npz.py)
        │  D4 canonical dedup · draw cap (≤35%) · MCTS soft value (td_level=4) · policy tail pruning
        │
        │   ┌─── Momoku Alpha-Beta Selfplay (datagen/momoku_ab_datagen.py, 50k nodes, 32C EPYC AVX512VNNI)
        │   ▼
        │   Multi-GPU KataGomo Relabeler (datagen/relabel_ab_to_npz.py, 4×RTX 4090 @ 128v)
        │       calibrated Value (T_cp=260, 0.65 MCTS + 0.25 AB + 0.10 out) + adaptive Policy fusion
        ▼
Two-Stage NNUE Training (training/scripts/train_mix9svq.sh, 1×5090D v2 or 4×4090 DDP BF16)
        │  Stage 1: Mix9s (continuous) ──► Stage 2: Mix9sVQ (65,536 codebook, rotation_trick) ──► export.py bin-lz4
        ▼
3-Tier Evaluation Funnel (eval/nnue_bench.py + Momoku verify-games)
        │  L1: Search-independent Oracle benchmark (1,600 pos @ 1,600v, zero noise, 8-sym)
        │  L2: Momoku 100ms/move matches on stc_tune_256.json (vs prev & vs Official Mix9sVQ)
        │  L3: Momoku SPRT + NNUE interface param recalibration on held-out ltc_validate_256.json
```

## Version Progression (`v1 → v7`)

| Version | Clean Data (AB / MCTS) | L1 `WR_MSE` ↓ | L1 `Val AUC` (Mid) ↑ | L1 `Pol_KL` ↓ / `Top-1` ↑ | L2 Elo vs Official `Mix9sVQ` |
|---|---|---:|---:|---|---:|
| **Official `Mix9sVQ`** | Reference | **0.0483** | **0.9417** (**0.917**) | **0.947** / **51.9%** | `0.0` |
| **`v1`** (raw `td0`) | `2.30M` (`0% / 100%`) | 0.0733 | 0.8407 (0.776) | 1.071 / 48.5% | `-360.9 ± 68.9` |
| **`v2`** (clean + `td4`) | `1.51M` (`0% / 100%`) | 0.0672 | 0.8744 (0.825) | 1.049 / 48.8% | `-338.0 ± 69.2` |
| **`v3`** (+Swap1 + `rotation_trick`) | `2.83M` (`0% / 100%`) | 0.0675 | 0.8702 (0.818) | 1.037 / 50.0% | `-243.1 ± 64.7` |
| **`v4`** (+Gold Superset 100k) | `5.86M` (`0% / 100%`) | 0.0656 | 0.8751 (0.824) | 1.029 / **50.6%** | `-208.2 ± 52.6` |
| **`v5`** (+0.97M `100v` Momoku AB) | `6.53M` (`15% / 85%`) | 0.0576 | 0.9060 (0.864) | 1.003 / 48.6% | `-158.5 ± 45.9` |
| **`v6`** (+4.72M `128v` AB + low-draw MCTS) | `11.57M` (`41% / 59%`) | **0.0533** | **0.9246** (**0.885**) | **0.962** / 50.4% (`Mid`/`End` 🏆) | `-141.7 ± 36.2` (**Value-Only `-21.7`**, Policy `-120.0`) |
| **`v7`** (+`b24c256` 8-sym dense KD, 0 trunc) | **`12.89M` (`37% / 63%`)** | 0.0546 | 0.9230 (`0.885`) | 0.974 / `50.5%` (`Mid Top-1 50.9%` 🏆) | **`-121.4 ± 38.9`** (Value-Only `-83.0`, **Policy `+81.6` gain → `-38.4`!**) |

Full recipes, losses, codebook stats, causal ablations, and per-bucket breakdowns live in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md).

## Directory Layout

- `docs/`
  - [`PITFALLS.md`](docs/PITFALLS.md): Verified hardware, CUDA, PyKeOps, VQ trainer, cross-paradigm data-label, and ops pitfalls.
  - [`BENCHMARKS.md`](docs/BENCHMARKS.md): FlashKataGomo SM 12.0 (RTX 5090D v2) & SM 8.0 (2× A100) throughput and quantization accuracy records.
  - [`EXPERIMENTS.md`](docs/EXPERIMENTS.md): Versioned `v1–v7` NNUE training ledger (recipes, losses, codebook utilization, L1 Oracle & L2 Elo causal ablations, decisive-ply forensics).
- `datagen/`
  - `momoku_ab_datagen.py`: Multi-worker persistent-UCI Momoku Alpha-Beta selfplay generator with KataGomo SGF openings, top-K perturbation, and tightened early-draw cutoffs.
  - `relabel_ab_to_npz.py`: Multi-GPU KataGomo `analysis` relabeler with D4 dedup, held-out opening exclusion, calibrated AB+MCTS value fusion, and adaptive MCTS+raw-NN policy fusion.
- `patches/`
  - `katagomo-sm120-fastcuda.patch`: FlashKataGomo SM 12.0 `int8` + 170-SM `microB=85` wave-alignment + kernel optimizations (base: `hzyhhzy/KataGomo@4f4b7dad`).
  - `katagomo-sm80-a100.patch`: A100 SM 8.0 guard (`__CUDA_ARCH__ >= 890`) + 108-SM `microB=54` wave alignment.
  - `trainer-d4-hard-symmetry.patch`: Native 3-layer hard-D4 symmetry, reverse line-encoding VQ folding, deterministic FP32 VQ search, and fixed pre-init VQ metric schema for `dotb1ue/pytorch-nnue-trainer@3aaf991`.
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
