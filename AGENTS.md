# momoku-infra Agent Guide (Env → KataGomo Datagen → Mix9 Trainer)

Single-page operational guide for coding agents and contributors running the 15×15 Freestyle Gomoku NNUE pipeline on **RTX 5090 (32 GiB)** and **RTX 5090 D v2 (24 GiB)**.

---

## 0. Unified Software Stack (Aligned with `vLLM main`)

Both `5090` and `5090dv2` run the **exact same isolated stack** (aligned with `vllm-project/vllm` `main` / `v0.35.0`):

| Component | Pinned Version | Notes |
|---|---|---|
| **Python** | `3.12` (`>=3.11,<3.15`) | Isolated venv — **never** use `--system-site-packages` |
| **PyTorch** | `torch==2.14.0+cu132` | From `https://download.pytorch.org/whl/cu132` (includes `cuda-toolkit==13.2.1`) |
| **Triton** | `3.8.0` | Bundled with `torch==2.14.0+cu132`; powers fused LineTable & chunked Triton VQ |
| **NVIDIA Driver** | `>= 595` (max CUDA `>= 13.2`) | Both `5090` (`595.71.05`, max 13.2) and `5090dv2` (`615.65.06`, max 13.4) verified |
| **PyKeOps** | **Not required** | Both profiles use SM80+ CUDA PTX `Flash-VQ` (with chunked Triton VQ fallback; 0 KeOps calls) |

---

## 1. Quickstart: 3-Step End-to-End Commands

Everything is wrapped in one entry point: [`scripts/pipeline.sh`](scripts/pipeline.sh) (`bash scripts/pipeline.sh --help`).

### Step 1 — 装环境 (Install Unified Environment)

```bash
# Standard Linux / WSL2 (installs isolated venv into training/trainer/.venv + compiles C++ ext)
bash scripts/pipeline.sh env
bash scripts/pipeline.sh doctor

# Optional PyTorch / PyPI mirror overrides (useful in bandwidth-restricted regions):
PYTORCH_INDEX_URL=https://download.pytorch.org/whl/cu132 \
PIP_INDEX_URL=https://pypi.org/simple \
bash scripts/pipeline.sh env
```

> **Reusable Container / Cloud VM Image Tip**: Many cloud GPU platforms only snapshot the root filesystem `/` when saving a custom image (excluding mounted data volumes). To bake the unified environment into a reusable image:
> ```bash
> PIP_NO_CACHE_DIR=1 VENV_DIR=/opt/momoku-venv bash scripts/setup_env.sh --recreate
> ln -sfn /opt/momoku-venv training/trainer/.venv
> rm -rf ~/.cache/pip ~/.cache/uv /tmp/*
> ```
> Keep datasets, checkpoints, SSH private keys, and API tokens **out of `/`**. On a new VM booted from that image, clone `momoku-infra` onto your data volume, symlink `training/trainer/.venv -> /opt/momoku-venv`, and run `/opt/momoku-venv/bin/python -m training.models.mix9 prepare --build-ext` (~5 s).

---

### Step 2 — KataGomo 造数据 (Build, Selfplay, Clean & Audit)

#### 2a. Compile FlashKataGomo (`sm_120a` for RTX 5090 / 5090 D v2)

```bash
CUDA_HOME=/usr/local/cuda KATAGOMO_DIR=/path/to/KataGomo \
  bash scripts/pipeline.sh katagomo-build sm_120a
# Produces: $KATAGOMO_DIR/build_fastcuda_sm_120a/katago
```

#### 2b. (Optional) Generate 100k NN-Balanced Freestyle Opening SGF Pool

```bash
PY=training/trainer/.venv/bin/python
"$PY" katagomo/scripts/build_balanced_swap1_pool.py \
  --katago "$KATAGOMO_DIR/build_fastcuda_sm_120a/katago" \
  --model /path/to/teacher_b24.bin.gz \
  --output-dir /path/to/startposes_gold_superset_100k \
  --exclude-json /path/to/momoku/bench/openings/stc_tune_256.json \
                 /path/to/momoku/bench/openings/ltc_validate_256.json
```

Update `startPosesFromSgfDir` in a copy of [`katagomo/configs/selfplay_f15_5090dv2_gold.cfg`](katagomo/configs/selfplay_f15_5090dv2_gold.cfg) (or use [`selfplay_f15_5090dv2_v2.cfg`](katagomo/configs/selfplay_f15_5090dv2_v2.cfg) for pure policy-init selfplay without SGF startposes).

#### 2c. Run FlashKataGomo MCTS Selfplay (Preset-Guarded)

All production selfplay runs validate `SELFPLAY_CFG` against a frozen preset (`presets/official_15m_baseline.yaml` by default) and write `run_manifest.json`:

```bash
# Dedicated GPU (e.g. RTX 5090) — validated against presets/official_15m_baseline.yaml
SELFPLAY_PRESET=official_15m_baseline \
KATAGO_BIN="$KATAGOMO_DIR/build_fastcuda_sm_120a/katago" \
SELFPLAY_CFG=/path/to/selfplay_f15_5090dv2_gold.cfg \
MODELS_DIR=/path/to/models_dir \
OUTPUT_DIR=/path/to/raw_selfplay_out \
DURATION_SECONDS=36000 \
  bash scripts/pipeline.sh selfplay

# Shared GPU managed by canhazgpu (e.g. RTX 5090 D v2)
USE_CANHAZGPU=1 GPUS=1 TIMEOUT=355m \
SELFPLAY_PRESET=official_15m_baseline \
KATAGO_BIN="$KATAGOMO_DIR/build_fastcuda_sm_120a/katago" \
SELFPLAY_CFG=/path/to/selfplay_f15_5090dv2_gold.cfg \
MODELS_DIR=/path/to/models_dir \
OUTPUT_DIR=/path/to/raw_selfplay_out \
DURATION_SECONDS=21000 \
  bash scripts/pipeline.sh selfplay
```

#### 2d. Alpha-Beta Selfplay, Streaming Teacher Labeling, Official Dataset Build & Direct Sync

```bash
# 1. AB Selfplay (CPU cluster — cap workers <= physical_cores; defaults to --preset official_15m_baseline)
bash scripts/pipeline.sh ab-datagen \
  --preset official_15m_baseline \
  --engine "$MOMOKU_ENGINE" \
  --openings-dir "$OPENINGS_DIR" \
  --official-weight "$OFFICIAL_NNUE" \
  --output-dir /path/to/ab_raw \
  --workers 30 \
  --stop-epoch "$STOP_EPOCH"

# 2. Streaming b24 Teacher Labeling (GPU)
bash scripts/pipeline.sh label-stream --help

# 3. Official Dataset Build (no global hard D4 dedup, dynamic AB lambda, 8-sym KD, 0 holdout leak, audit.json)
bash scripts/pipeline.sh build-dataset --config /path/to/build_15m.yaml
bash scripts/pipeline.sh audit-dataset --dir /path/to/audited_dataset

# 4. Direct Host-to-Host Sync (forbids ProxyJump/relays, verifies every shard SHA-256 end-to-end)
MOMOKU_SYNC_FORBID_HOSTS="<metered_relay_host>" \
  bash scripts/pipeline.sh sync-direct \
    --src /path/to/audited_dataset \
    --dest-host root@<gpu_host_ip> --dest-port <port> --identity /root/.ssh/id_ed25519_direct \
    --dest-dir /path/to/remote_dataset
```

#### 2e. Legacy Single-Dir Cleaning & Scaling Utilities

```bash
# Legacy D4-dedup cleaner (deprecated for official training; keep for legacy inspection only)
bash scripts/pipeline.sh clean /path/to/raw_selfplay_out/tdata /path/to/clean_mcts/train --source-stage raw_mcts
```

---

### Step 3 — Mix9 / Mix9sVQ 训练与导出 (Parity Gate → S1 → S2 → `.bin.lz4`)

Both profiles run the **exact same unified compute & data path** (`BS=4096`, `dataset_type=gpu_katago_tensor` with Triton unpack+D4 symmetry & automatic VRAM/Pinned-RAM tiering, `fused=1`, `graph=1` via TorchInductor `CUDAGraphTrees` `_CompiledDualTower`, GPU Triton 11-cell `line_encoding`, `dynamo=inductor/reduce-overhead`, `vq=flash` with automatic chunked-Triton fallback):

| Profile | GPU & VRAM | Data / LineTable / VQ | Verified `torch 2.14.0+cu132` Full-Dataset (`DS-v7`, 263 shards) Throughput (`BS=4096`) |
|---|---|---|---|
| `5090` | RTX 5090 (32 GiB) | `gpu_katago_tensor` (`0.069 ms/b`, `6.26 GiB` VRAM) + `graph-fused` + `flash` VQ | S1 **`66.8–67.3 it/s`** (`274k–276k/s`, `14.9 ms/st`) · S2 **`41.3–41.5 it/s`** (`170k/s`, `98–99%` GPU, `475W`) |
| `5090dv2` | RTX 5090 D v2 (24 GiB) | `gpu_katago_tensor` (auto VRAM / Pinned-RAM tier) + `graph-fused` + `flash` VQ | S1 **`53.0–56.5+ it/s`** · S2 **`30.9–32.2+ it/s`** |

Full `v7`-exposure two-stage run (`48k` S1 + `14k` S2 + EMA validation + export): **`~19–20 min`** end-to-end on 1× RTX 5090 (`~11.9 min` S1 + `~5.6 min` S2 + validation/export).

#### 3a. Run Zero-KeOps GPU Parity Gate (Once After Code Changes)

```bash
# Dedicated RTX 5090 — verifies S1 (BS=2048) & S2 (BS=8192) for official_15m_baseline
bash scripts/pipeline.sh parity 5090 --preset official_15m_baseline

# Shared RTX 5090 D v2 (canhazgpu)
gpu run -g 1 -n mix9-parity -- bash scripts/pipeline.sh parity 5090dv2 --preset official_15m_baseline
```

Writes the code-fingerprinted stamp `training/trainer/.mix9_parity_ok.json` covering the preset's stage batch sizes (required by `--require-parity`).

#### 3b. Drop Linux Page Cache (Prevent `PipelineCapacityError`)

`pytorch-nnue-trainer` checks Linux `/proc/meminfo` `MemFree` (not `MemAvailable`). If `MemFree < decoded_cache_bytes + 2 GiB`, `preflight.py` aborts before Stage 1. Drop page cache first:

```bash
sync && echo 3 > /proc/sys/vm/drop_caches
```

#### 3c. Launch End-to-End Two-Stage Training (Frozen Preset: S1 `Mix9s` → S2 `Mix9sVQ` → `model.bin.lz4`)

Dataset layouts accepted by `--data`:
- Flat audited directory (official builder output): `<data>/*.npz` + `<data>/audit.json` (pass `--val-dirs /path/to/vdata_mcts /path/to/vdata_ab`)
- Simple layout: `<data>/train/*.npz` + `<data>/val/*.npz` (auto-detected)
- v7 4+2 layout: `<data>/{mcts_v5,mcts_inc,ab_w1,ab_w2}` + `<data>/{vdata_mcts,vdata_ab}` (auto-detected)

```bash
# Dedicated RTX 5090 — frozen official_15m_baseline (enforces parity stamp + audit.json SHA-256!)
bash scripts/pipeline.sh train-preset 5090 official_15m_baseline \
  /path/to/audited_dataset /path/to/run_out_pilot pilot --val-dirs /path/to/vdata_mcts /path/to/vdata_ab
bash scripts/pipeline.sh train-preset 5090 official_15m_baseline \
  /path/to/audited_dataset /path/to/run_out_full  full  --val-dirs /path/to/vdata_mcts /path/to/vdata_ab

# Shared RTX 5090 D v2 (canhazgpu)
gpu run -g 1 -n mix9-full -- bash scripts/pipeline.sh train-preset 5090dv2 official_15m_baseline \
  /path/to/audited_dataset /path/to/run_out full  --val-dirs /path/to/vdata_mcts /path/to/vdata_ab
```

Outputs in `/path/to/run_out`:
- `recipe.json`, `stage1.yaml`, `stage2.yaml`
- `mix9s/ckpts/` (Stage 1 checkpoints & verified final EMA)
- `mix9svq/ckpts/` (Stage 2 checkpoints & verified final EMA)
- `model.bin.lz4` and `model.sha256`

To resume an interrupted Stage 2 run, re-run the **exact same command** with `--resume`.

#### 3d. Verify Exported Weight & Run L1 Oracle Eval

```bash
(cd /path/to/run_out && sha256sum -c model.sha256)
"$MOMOKU_ENGINE" bench --depth 3 --nnue /path/to/run_out/model.bin.lz4

# Search-independent L1 Oracle evaluation
training/trainer/.venv/bin/python -m eval.nnue_bench \
  --engine "$MOMOKU_ENGINE" \
  --oracle /path/to/oracle_v2-exclusive.jsonl \
  --weight /path/to/run_out/model.bin.lz4 \
  --output /path/to/run_out/oracle_eval.json
```

---

## 2. Hard Guardrails for Agents

1. **Frozen Preset & Zero Ad-Hoc Scripts**: Production datagen, dataset builds, direct transfers, and training MUST invoke `scripts/pipeline.sh` against a committed `presets/*.yaml` file (default: `official_15m_baseline`). Never write ad-hoc one-off datagen/build/train scripts on remote hosts or silently alter hyperparameters (`cheapSearchProb`, AB `nodes`, `kd_alpha`, `ema_decay`, etc.) without creating an explicit single-variable preset/override.
2. **Direct Transfer Only (Zero Relay Traffic Burn)**: Always transfer large datasets between compute hosts via `bash scripts/pipeline.sh sync-direct` with `MOMOKU_SYNC_FORBID_HOSTS` set to any metered bastion/coordinator. Never route multi-GB `.npz` transfers through `ProxyJump` or a local workstation.
3. **PR-Only into `main`**: Direct pushes to `mglyn/momoku-infra` `main` are blocked by GitHub Rulesets. Always develop on a feature branch/worktree and open a PR; `Python Unit & Parity Tests (CPU)` CI must pass before merge.
2. **Never use `--system-site-packages`**: Host/conda images often carry stale `torch 2.7` / `cu128` that breaks SM120 Triton VQ. Always create an isolated venv via `scripts/setup_env.sh`.
3. **Never combine legacy unfused `MOMOKU_FUSE_LINES=0` with `MOMOKU_GRAPH_LINES=1` under `reduce-overhead`**: On unified `torch==2.14.0+cu132` (`>= 2.10`), legacy `make_graphed_callables` inside Inductor `CUDAGraphTrees` triggers `CUDA_ERROR_ILLEGAL_ADDRESS`. Both profiles use `MOMOKU_FUSE_LINES=1` + `MOMOKU_GRAPH_LINES=1` (`backend="graph-fused"`), which compiles both towers through `@torch.library.custom_op` + native Inductor `CUDAGraphTrees` (`_CompiledDualTower`) with zero nested graph conflicts (`preflight.py` hard-blocks the unsafe unfused combination).
4. **Never leak held-out books**: Exclude `stc_tune_256.json` and `ltc_validate_256.json` from all opening pools and training/validation datasets (`preflight.py` hard-blocks references to them).
5. **Respect `canhazgpu` on shared GPU hosts**: Run `gpu status` before launching and always wrap GPU jobs with `gpu run -g 1 -n <name> -- ...`.
6. **Never commit datasets, checkpoints, `.bin.lz4`, or private credentials**: Keep all generated data/artifacts outside the repo tree.
7. **Run local CPU tests before opening any PR**:
   ```bash
   CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD:$PWD/training/trainer" \
     training/trainer/.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
   CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD:$PWD/training/trainer" \
     training/trainer/.venv/bin/python tests/verify_line_table.py
   ```
