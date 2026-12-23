# momoku-infra Guide (Modular Stage-by-Stage NNUE Training Pipeline)

End-to-end 15×15 Freestyle Gomoku NNUE pipeline for **Mix9s / Mix9sVQ** on **RTX 5090 (32 GiB)** and **RTX 5090 D v2 (24 GiB)** (with optional CPU workers for Alpha-Beta selfplay).

Every stage is an **independent script with its verified best defaults baked directly into the code & config** (single source of truth). `scripts/pipeline.sh` is a thin convenience wrapper over each stage.

---

## 0. Development & Experiment Discipline

1. **Defaults are the single source of truth**: Every production run uses the repository's default parameters out of the box (no hidden one-off scripts or silent parameter edits).
2. **One variable per ablation**: To test an idea, start from the default stage command and override **one** CLI flag or config field at a time (e.g., `--nodes 100000`, `--kd-alpha 0.65`, `--ema-decay 0.9995`).
3. **Promote winners via PR**: Once a single-variable change is verified stronger in held-out evaluation, open a clean PR updating the default parameter in code/config and documenting the rationale.

---

## 1. Unified Software Stack (Aligned with `vLLM main`)

Both `5090` and `5090dv2` run the exact same isolated stack:

| Component | Pinned Version | Notes |
|---|---|---|
| **Python** | `3.12` (`>=3.11,<3.15`) | Isolated venv — **never** use `--system-site-packages` |
| **PyTorch** | `torch==2.14.0+cu132` | From `https://download.pytorch.org/whl/cu132` (includes `cuda-toolkit==13.2.1`) |
| **Triton** | `3.8.0` | Bundled with `torch==2.14.0+cu132`; powers fused LineTable & chunked Triton VQ |
| **NVIDIA Driver** | `>= 595` (max CUDA `>= 13.2`) | Verified on RTX 5090 & RTX 5090 D v2 |
| **PyKeOps** | **Not required** | Uses SM80+ CUDA PTX `Flash-VQ` (with chunked Triton VQ fallback) |

---

## 2. Stage-by-Stage Pipeline

Each stage can be run independently on the most suitable machine (GPU for MCTS / b24 labeling / Mix9 training; CPU hosts for AB selfplay).

### Stage 0 — Install Environment (or Bake a Reusable Cloud / AutoDL Image)

```bash
# Standard Linux / WSL2 (installs isolated venv into training/trainer/.venv + compiles C++ extensions)
bash scripts/pipeline.sh env
bash scripts/pipeline.sh doctor
```

> **Reusable Container / Cloud VM Image (e.g. AutoDL)**:
> Cloud GPU platforms typically snapshot only the root filesystem `/` (excluding mounted data volumes). To bake a clean reusable image:
> ```bash
> PIP_NO_CACHE_DIR=1 VENV_DIR=/opt/momoku-venv bash scripts/setup_env.sh --recreate
> ln -sfn /opt/momoku-venv training/trainer/.venv
> rm -rf ~/.cache/pip ~/.cache/uv /tmp/*
> ```
> Keep datasets, checkpoints, SSH private keys, and tokens **out of `/`**. On a new instance booted from that image, clone `momoku-infra` onto your data volume, symlink `training/trainer/.venv -> /opt/momoku-venv`, and run `/opt/momoku-venv/bin/python -m training.models.mix9 prepare --build-ext` (~5 s).

---

### Stage 1 — MCTS Selfplay (GPU: RTX 5090 / 5090 D v2)

Verified defaults (`katagomo/configs/selfplay_f15_5090dv2_gold.cfg`): `400v` full / `100v` cheap (`cheapSearchProb=0.75`), `maxMovesPerGame=110`, `earlyDrawThreshold=0.85` / `4` turns / `0.92` prob, `50%` SGF pool + `50%` policy-init.

```bash
# 1a. Build FlashKataGomo (SM 12.0)
CUDA_HOME=/usr/local/cuda KATAGOMO_DIR=/path/to/KataGomo \
  bash scripts/pipeline.sh katagomo-build sm_120a

# 1b. (Optional) Generate NN-balanced Freestyle opening SGF pool (strictly excluding eval books)
training/trainer/.venv/bin/python katagomo/scripts/build_balanced_swap1_pool.py \
  --katago "$KATAGOMO_DIR/build_fastcuda_sm_120a/katago" \
  --model /path/to/teacher_b24.bin.gz \
  --output-dir /path/to/startposes_pool \
  --exclude-json /path/to/momoku/bench/openings/stc_tune_256.json \
                 /path/to/momoku/bench/openings/ltc_validate_256.json

# 1c. Run MCTS selfplay (dedicated GPU)
KATAGO_BIN="$KATAGOMO_DIR/build_fastcuda_sm_120a/katago" \
STARTPOSES_DIR=/path/to/startposes_pool \
MODELS_DIR=/path/to/models_dir \
OUTPUT_DIR=/path/to/raw_mcts_out \
DURATION_SECONDS=36000 \
  bash scripts/pipeline.sh selfplay

# Shared GPU managed by canhazgpu (e.g. RTX 5090 D v2): add USE_CANHAZGPU=1 GPUS=1 TIMEOUT=355m
```

---

### Stage 2 — Alpha-Beta Selfplay (CPU Cluster or Local CPU)

Verified defaults (`datagen/momoku_ab_datagen.py`): `50,000` nodes/move, `perturb_prob=0.10` (`ply < 28`), `draw_min_ply=100`, `draw_consec=8`, `draw_max_cp=20`, `draw_max_ply=150`, `draw_grace_max_ply=185`. Produces compact `.jsonl.gz` shards (~5.5 MB per 1M positions).

```bash
bash scripts/pipeline.sh ab-datagen \
  --engine /path/to/momoku_release \
  --openings-dir /path/to/startposes_pool \
  --official-weight /path/to/official_mix9.bin.lz4 \
  --output-dir /path/to/ab_raw_out \
  --workers 16 \
  --stop-epoch "$STOP_EPOCH"
```

---

### Stage 3 — Streaming Teacher Labeling (GPU)

`label-stream` (`datagen/label_teacher_stream.py`) natively consumes **both** MCTS `.npz` shards (`<mcts_out>/<model>/tdata`) **and** Alpha-Beta `.jsonl.gz` shards (`<ab_raw_out>`) via persistent 8-symmetry `katago evalraw -stdio` (~`32k evals/s` on 1× RTX 5090, 100% AB teacher hit rate, zero intermediate `relabel-ab` step needed):

```bash
# 3a. MCTS .npz shards -> 8-sym b24 streaming teacher cache (.npz)
bash scripts/pipeline.sh label-stream \
  --katago "$KATAGOMO_DIR/build_fastcuda_sm_120a/katago" \
  --model /path/to/teacher_b24.bin.gz \
  --in-dir /path/to/raw_mcts_out/<model_name>/tdata \
  --out-dir /path/to/teacher_mcts_out

# 3b. Alpha-Beta .jsonl.gz shards -> 8-sym b24 streaming teacher cache (.npz) directly
bash scripts/pipeline.sh label-stream \
  --katago "$KATAGOMO_DIR/build_fastcuda_sm_120a/katago" \
  --model /path/to/teacher_b24.bin.gz \
  --in-dir /path/to/ab_raw_out \
  --out-dir /path/to/teacher_ab_out
```

> Legacy/optional: `bash scripts/pipeline.sh relabel-ab` (`datagen/relabel_ab_to_npz.py`) is retained only if you explicitly want KataGomo MCTS `analysis` search labels on AB `.jsonl.gz`.

---

### Stage 4 — Dataset Build & Reload-From-Disk Audit

Verified defaults (`datagen/build_dataset.py`): 50% MCTS + 50% AB, **no global hard D4 dedup**, uniform soft teacher KD (`kd_alpha=0.75`), dynamic AB value lambda + `WinrateModel(T=200, mate=20000)`, `ply < 55: 89%` / `ply >= 55: 11%`, and reload-from-disk `audit.json` SHA-256 verification.

Holdout book exclusion is **opt-in per manifest / audit invocation**: always configure `exclude_json_books` and `exclude_jsonl_bench` in `build_config.yaml` (and pass matching `--exclude-json` / `--exclude-jsonl` to standalone `audit-dataset`) so zero-leakage is enforced and verified across all 8 symmetries:

```yaml
# Example build_config.yaml (all recipe parameters default to verified values)
output_dir: /path/to/audited_dataset
total_rows: 15000000
raw_mcts_sources:
  - { name: mcts_main, src_dir: /path/to/raw_mcts_out/<model_name>/tdata }
raw_ab_sources:
  - { name: ab_main, src_dir: /path/to/ab_raw_out }
teacher_sources:
  - { name: tea_mcts, mode: evalraw_npz, src_dir: /path/to/teacher_mcts_out }
  - { name: tea_ab,   mode: evalraw_npz, src_dir: /path/to/teacher_ab_out }
exclude_json_books:
  - /path/to/momoku/bench/openings/stc_tune_256.json
  - /path/to/momoku/bench/openings/ltc_validate_256.json
exclude_jsonl_bench:
  - /path/to/oracle_bench.jsonl
```

```bash
# Build audited dataset from a YAML source manifest
# Tip: pass --teacher-cache-dir to reuse SHA-256-verified deduplicated Phase 1 teacher buckets across recipe iterations,
# --workers (0=auto <= min(8, nproc//2)), and --npz-compress-level (default 1 for fast zlib).
bash scripts/pipeline.sh build-dataset --config /path/to/build_config.yaml \
  --teacher-cache-dir /path/to/teacher_index_cache

# Independent reload-from-disk audit (pass holdout books to re-verify 8-sym zero leakage)
bash scripts/pipeline.sh audit-dataset \
  --dir /path/to/audited_dataset \
  --exclude-json /path/to/momoku/bench/openings/stc_tune_256.json \
                 /path/to/momoku/bench/openings/ltc_validate_256.json \
  --exclude-jsonl /path/to/oracle_bench.jsonl
```

---

### Stage 5 — Mix9s → Mix9sVQ Training & Export (RTX 5090 / 5090 D v2)

Verified default training schedule (`python -m training.models.mix9 train`):
- **Stage 1 (`mix9s`)**: `BS=2048`, `400,000` steps, `lr=0.001`, `step(10k, ×0.9)`, `ema_decay=0.9999`, `val=20k`, `save=40k`
- **Stage 2 (`mix9svq`)**: `BS=8192`, `40,000` steps, `lr=0.001`, `step(2k, ×0.9)`, `ema_decay=0.9999`, `vq_ema_decay=0.995`, `rotation_trick=false`, `val=4k`, `save=8k`
- Powered by **Full-Step CUDA Graph** (`FullStepGraphRunner`) + Triton fused `LineTable` + SM80+ `Flash-VQ` (`~175 it/s` S1 and `~47 it/s` S2 on 1× RTX 5090, ~52 min end-to-end).

```bash
# 5a. Run zero-KeOps GPU numerical parity gate (default S1 BS=2048, S2 BS=8192; run once after code changes)
bash scripts/pipeline.sh parity 5090
# On shared canhazgpu hosts:
#   gpu run -g 1 -n mix9-parity -- bash scripts/pipeline.sh parity 5090dv2

# 5b. Fast pilot smoke test (128 + 64 steps with mid-run validation & checkpointing)
bash scripts/pipeline.sh train 5090 /path/to/audited_dataset /path/to/run_pilot pilot \
  --val-dirs /path/to/vdata_mcts /path/to/vdata_ab --require-dataset-audit

# 5c. Full two-stage production training -> model.bin.lz4 (+ model.sha256)
bash scripts/pipeline.sh train 5090 /path/to/audited_dataset /path/to/run_full full \
  --val-dirs /path/to/vdata_mcts /path/to/vdata_ab --require-dataset-audit

# 5d. Verify exported weight
(cd /path/to/run_full && sha256sum -c model.sha256)
"$MOMOKU_ENGINE" bench --depth 3 --nnue /path/to/run_full/model.bin.lz4
```

To resume an interrupted Stage 2 run, re-run the exact same command with `--resume`.

> **Active Experiment Findings**: See [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) and [`docs/PITFALLS.md`](docs/PITFALLS.md) for the latest verified single-variable results (`cosine` LR vs `step`, `value_policy_ratio` `4 → 2`, policy temperature sharpening `T=0.65`, MCTS Value/Policy KD decoupling, and 30M scaling) before launching new ablations.

---

### Stage 6 — Two-Track Model Checkup & Double Real-Clock Evaluation (`eval/model_checkup.py`)

Never judge data or target-label changes by training/validation loss on modified targets, and **retire fixed-node (`50k`/`200k`) arenas as playing-strength judges** (fixed nodes ignore tree-shape/NPS differences and cause ranking inversions vs real clock play). Always run:
1. **Track 1 (5s diagnostic X-Ray)**: Weight anatomy + frozen `1,600v` MCTS Oracle Value/Policy X-Ray + Track 1C 3-Gap slices (`bal_lt020`, `mid13_30_bal`, `mid13_30_vct`, `open_5_12`, `cheb_le4`/`cheb_ge5`) + `--raw-logit-probe`.
2. **Track 2 — Mandatory Double Real-Clock `20+0.2` (`500` games = `250` pairs each on `stc_tune_256.json`, identical pinned `momoku` `git_rev`)**:
   - **White-Box `20+0.2` Clock** (`--arena-mode clock --arena-tc 20+0.2`): Pure NNUE search strength with scale-sensitive `PolicyLmr`/`Razor`/`Futility` disabled.
   - **Default `master` `20+0.2` Clock** (`--arena-mode clock --arena-tc 20+0.2 --arena-no-whitebox`): Production Momoku strength with unmodified heuristics.

```bash
# Track 1 (+ raw-logit probe) + Track 2 White-Box 20+0.2 Clock (250 pairs = 500 games on stc_tune_256.json):
# Note: omit --workers to use the safe <= physical_cores auto-cap (e.g., 32 on 64-vCPU, 16 on 32-vCPU, 12 on 24-CPU hosts).
bash scripts/pipeline.sh compare-models \
  --ref OFFICIAL=/path/to/official_mix9.bin.lz4 \
  --candidates cand=/path/to/run_full/model.bin.lz4 \
  --engine /path/to/momoku_release \
  --oracle /path/to/oracle_bench_1600.jsonl \
  --raw-logit-probe /path/to/raw_logit_probe \
  --with-arena \
  --arena-mode clock --arena-tc 20+0.2 \
  --momoku-repo /path/to/momoku \
  --openings /path/to/momoku/bench/openings/stc_tune_256.json \
  --pairs 250 --seed 20261221 \
  --output /path/to/checkup_wb_clock

# Track 2 Default master 20+0.2 Clock (add --arena-no-whitebox on the exact same momoku git_rev):
bash scripts/pipeline.sh compare-models \
  --ref OFFICIAL=/path/to/official_mix9.bin.lz4 \
  --candidates cand=/path/to/run_full/model.bin.lz4 \
  --engine /path/to/momoku_release \
  --oracle /path/to/oracle_bench_1600.jsonl \
  --raw-logit-probe /path/to/raw_logit_probe \
  --with-arena \
  --arena-mode clock --arena-tc 20+0.2 --arena-no-whitebox \
  --momoku-repo /path/to/momoku \
  --openings /path/to/momoku/bench/openings/stc_tune_256.json \
  --pairs 250 --seed 20261221 \
  --output /path/to/checkup_default_clock
```

Once a candidate wins cleanly on **both** Double Real-Clock `20+0.2` tracks, run Momoku's real-clock STC `10+0.1` and held-out LTC `60+0.6` Pentanomial SPRT release gates (never use `ltc_validate_256.json` during iterative tuning).

---

## 3. Repository Guardrails

1. **PR-Only into `main`**: Develop on a feature branch/worktree and open a PR; `Python Unit & Parity Tests (CPU)` CI must pass before merge.
2. **Never use `--system-site-packages`**: Always use the isolated venv from `scripts/setup_env.sh`.
3. **Never leak held-out evaluation books**: Exclude `stc_tune_256.json`, `ltc_validate_256.json`, and oracle JSONLs from all opening pools and datasets.
4. **Never commit datasets, checkpoints, `.bin.lz4`, private IPs, or SSH keys**.
5. **Run local CPU tests before opening a PR**:
   ```bash
   CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD:$PWD/training/trainer" \
     training/trainer/.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
   CUDA_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD:$PWD/training/trainer" \
     training/trainer/.venv/bin/python tests/verify_line_table.py
   ```
