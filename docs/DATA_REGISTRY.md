# Data Pool Registry & Model Lineage Guide

Machine-readable source of truth: [`datagen/data_registry.yaml`](../datagen/data_registry.yaml)  
CLI & validation helper: [`datagen/lineage.py`](../datagen/lineage.py)

Every raw MCTS / Alpha-Beta selfplay batch and teacher cache MUST be registered with an immutable `pool_id`, exact generation provenance, and lifecycle status (`active`, `quarantined`, `deprecated`, `deleted`, or `planned`) **before** being referenced in any dataset build config.

---

## 1. Registered Data Pools

### 1.1 MCTS Raw Pools (`KataGomo b24c256h8tflrs`, `400v` full / `100v` cheap 75%)

| `pool_id` | Status | Mainline | Date | Raw Rows | Measured Draw | Opening Book | Draw Policy | Notes |
|---|---|---:|---|---:|---|---|---|---|
| **`MCTS-v3-gold`** | **`active`** | **Yes** | `2026-12-15` | `7,822,582` | `td4 D=49.5%` / `td0 D=53.9%` (`55+ D=72.9%`) | `startposes_gold_superset_100k` (50%) + native (50%) | `maxMoves=110, earlyDraw=0.85/4t/0.92` | Primary mainline MCTS pool (`gold.cfg`; `rows_raw=7,822,582` is the historical registered teacher-paired count, while a full on-disk NPZ scan covers `7,830,622` raw rows). Full-pool parity audit (`7,830,622` NPZ rows): `15.82%` (`1,238,862`) illegal 2-stone handicap (`D=0.0238, abs(v)=0.9699`) MUST be dropped via `mcts_parity_policy=drop_invalid`; remaining `84.18%` (`6,591,760`) legal rows are draw-heavy (`td4 D=0.4951 / td0 D=0.5386, mean_ply=40.8`) and include `~341k` `ply>=111` rows (`mcts_max_ply=95` required). |
| **`MCTS-v5-tight`** | **`active`** | **Yes** | `2026-12-21` | `2,241,537` | `td4 D=41.6%` / `td0 D=41.9%` (`55+ D=50.2%`) | `startposes_gold_superset_100k` (50%) + native (50%) | `maxMoves=110, earlyDraw=0.85/4t/0.92` | Exact parameter parity with `MCTS-v3-gold` (`w1..w3`). Full-pool parity audit: `18.46%` (`413,782`) illegal 2-stone handicap (`D=0.0107, abs(v)=0.9824`) dropped via `drop_invalid`; remaining `81.54%` (`1,827,755`) legal rows have `td4 D=0.4161 / td0 D=0.4189, mean_ply=30.9`. |
| `MCTS-v1-400v` | `active` | No | `2026-12-13` | `798,564` | `n/a` | Native policy-init | `maxMoves=225` | Initial 400v batch; different opening/draw spec from mainline. |
| `MCTS-v2-swap1` | `active` | No | `2026-12-14` | `1,915,190` | `n/a` | `startposes_swap1_30k` | `maxMoves=225` | Swap1 30k batch; different opening/draw spec from mainline. |
| `MCTS-v4-loose` | `quarantined` | No | `2026-12-20` | `4,153,027` | `n/a` | `startposes_gold_superset_100k` (50%) + native (50%) | `maxMoves=225, earlyDraw=0.95/8t/0.75` | Looser early-draw cutoff than mainline `gold.cfg`. |

### 1.2 Alpha-Beta Raw Pools (`Momoku`)

| `pool_id` | Status | Mainline | Date | Raw Rows | Engine · Weights · Nodes · Format | Known Defect / Caveat |
|---|---|---:|---|---:|---|---|
| **`AB-v4-wide-50k`** | **`active`** | **Yes** | `2026-12-24` | `15,291,874` | `Momoku@b7e8cc5` (`26944e70`) · Official `6bc0d1b0` · `50k` · **`v2`** | Clean wide-opening (`startposes_gold_superset_100k`, `78.19% five`, `5.46% draw_cap`, `0% bd="?"`, `49.7% center / 33.5% mid / 16.8% edge`). |
| `AB-v3-bal5` | `quarantined` | No | `2026-12-23` | `8,655,724` *(clean)* | Modern Momoku · Official `6bc0d1b0` · `50k` · `v2` | Clean engine/weight/format, but **narrow 5-ply center openings only** (standalone collapses AB unique boards `-37.5%`). |
| `AB-v1a-w1` | **`deprecated`** | No | `2026-12-15` | `1,190,415` | Early Momoku · legacy · **`v1` (no `bd`)** | **BLOCKED**: `v1` omits exact/bound `bd` markers (`bd="?"`); early weaker binary. |
| `AB-v1b-w2` | **`deprecated`** | No | `2026-12-15` | `5,008,286` | Early Momoku · legacy · **`v1` (no `bd`)** | **BLOCKED**: Same `v1` missing-`bd` defect; made up `24.8%` of `P9/P10` AB half. |
| `AB-v2a-w3` | **`deprecated`** | No | `2026-12-18` | `3,008,277` | Dec 18 Momoku · weak `v7.1_pure_b24_kd` · `20k` · `v2` | **BLOCKED**: Weak self-trained `v7.1` (`-150..-200 Elo`) selfplay at shallow `20k` nodes; `0%` official weight play. |
| `AB-v2b-w4` | **`deprecated`** | No | `2026-12-18` | `3,008,107` | Dec 18 Momoku · weak `v7.1_96k_lr18` · `20k` · `v2` | **BLOCKED**: Same weak `v7.1` `20k` shallow selfplay defect. |
| `AB-v2c-cf10` | **`deprecated`** | No | `2026-12-18` | `1,000,000` | Dec 18 Momoku · weak `v7.1_96k_lr18` · `20k` · `v2` | **BLOCKED**: Weak `v7.1` `20k` counterfactual branches (falsified `+2.1 ± 21.5`). |

### 1.3 Teacher Caches (`KataGomo b24 8-sym vcf=1`)

| `pool_id` | Status | Date | Rows | Notes / Defect |
|---|---|---|---:|---|
| **`TEACHER-mcts-gold-b24`** | **`active`** | `2026-12-16` | `7,822,582` | Paired `b24` 8-sym `vcf=1` teacher cache for `MCTS-v3-gold`. |
| **`TEACHER-mcts-tight-b24`** | **`active`** | `2026-12-21` | `2,241,537` | Paired `b24` 8-sym `vcf=1` teacher cache for `MCTS-v5-tight` (`w1..w3`). |
| **`TEACHER-ab-v4-wide-b24`** | **`active`** | `2026-12-24` | `15,289,689` | Verified paired `b24` 8-sym `vcf=1` teacher cache for `AB-v4-wide-50k` (`1,536` shards). |
| **`TEACHER-ab-v4-400v-s350`** | **`active`** | `2026-12-25` | `2,987,502` | Pure `400v` noise-free `KataGomo-opt b24` MCTS teacher cache (`60` shards, `66,266` games, `mean_wld=[0.3707, 0.3504, 0.2789]`, `plan_sha256=b8dcbeb1c6335591`) for `AB-v4-wide-50k` IID shards `[0, 350)`. |
| `TEACHER-ab-bal5-b24` | `quarantined` | `2026-12-23` | `8,655,724` | Paired with quarantined narrow-opening `AB-v3-bal5` pool. |
| `TEACHER-dsv9-orphan` | **`deprecated`** | `2026-12-19` | `18,247,827` | Orphaned pure-`b24` teacher-only shards (`evalraw_out_dsv9`) without matching raw AB/MCTS source files. |

---

## 2. Fail-Closed Build & Lineage Workflow

1. **Enforce registry & `v2` AB schema in every dataset build YAML**:
   ```yaml
   registry_path: datagen/data_registry.yaml
   allow_deprecated_pools: false
   allow_quarantined_pools: false   # set true only when intentionally mixing a quarantined auxiliary pool
   min_ab_record_version: 2         # fail-closed on legacy v1 AB records missing `bd`
   ```
   Every entry in `raw_mcts_sources` and `raw_ab_sources` declares its registered `pool_id`. `datagen/build_dataset.py` refuses unregistered, `deprecated`, `deleted`, or `planned` pools fail-closed and writes resolved `pool_lineage` into `manifest.json`.

2. **Pre-check any raw pool or build YAML before launching**:
   ```bash
   python3 datagen/validate_pool.py --pool-dir /path/to/mcts_pool --kind mcts --max-legal-mean-d 0.48 --max-legal-soft-draw-frac 0.35
   python3 datagen/lineage.py list-pools
   python3 datagen/lineage.py check-config --config build_clean.yaml --no-quarantined --min-ab-version 2
   ```
   Every registered raw pool with `measured_stats` displays its verified draw rate directly in `list-pools`, and `build_dataset.py` records separate `raw_mean_wld`, `teacher_mean_wld`, `blended_mean_wld`, and `blended_soft_draw_frac` for the MCTS half and AB half inside `manifest.json`.

3. **Bind full lineage to every exported model (`.bin.lz4` → training → dataset → raw pools)**:
   ```bash
   python3 datagen/lineage.py record-model \
     --model /path/to/run/model.bin.lz4 \
     --dataset-dir /path/to/dataset \
     --label my_model_v1 \
     --s1-config /path/to/run/stage1.yaml \
     --s2-config /path/to/run/stage2.yaml \
     --output /path/to/run/model_lineage.json

   python3 datagen/lineage.py trace /path/to/run/model_lineage.json
   ```
