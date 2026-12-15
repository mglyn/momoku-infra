#!/usr/bin/env python3
"""Multi-GPU KataGomo relabeler for Momoku Alpha-Beta selfplay (.jsonl.gz -> .npz).

Upgraded v6 recipe:
  - Supports multiple `--input-dirs` and multi-GPU parallel relabeling (`--gpu-ids 0,1,2,3`).
  - Excludes all held-out benchmark D4 keys (`stc_tune_256.json`, `ltc_validate_256.json`).
  - Globally deduplicates by D4 canonical hash BEFORE GPU inference.
  - Calibrated Value fusion:
      * Normal moves: `0.65 * MCTS_WDL + 0.25 * AB_WDL(T_cp=260) + 0.10 * outcome`
      * Forced mates (`|sc| >= 20000`): `0.70 * AB_mate + 0.30 * MCTS_WDL`
  - Adaptive Policy fusion (zero extra GPU cost):
      * Non-forced moves (`top1_mcts < 0.85`): `(1-w) * MCTS_visit_policy + w * raw_NN_policy` (default w=0.20)
      * Forced / only-moves (`top1_mcts >= 0.85`): 100% MCTS visit policy (never dilutes forced tactics)
  - Emits standard 50,000-row KataGomo-schema `.npz` shards directly consumable by `pytorch-nnue-trainer`.
"""

import argparse
import glob
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
import numpy as np


BOARD_SIZE = 15
GTP_COLS = "ABCDEFGHJKLMNOP"  # skips 'I'


def xy_to_gtp(x: int, y: int) -> str:
    return f"{GTP_COLS[x]}{BOARD_SIZE - y}"


def gtp_to_xy_idx(gtp: str) -> int:
    s = gtp.strip().upper()
    if s in ("PASS", "RESIGN") or len(s) < 2:
        return -1
    col = GTP_COLS.find(s[0])
    if col < 0:
        return -1
    try:
        row = int(s[1:])
    except ValueError:
        return -1
    y = BOARD_SIZE - row
    if 0 <= col < BOARD_SIZE and 0 <= y < BOARD_SIZE:
        return y * BOARD_SIZE + col
    return -1


_RNG_HASH = np.random.default_rng(0xD4AB1234567890EF)
_W_OWN = _RNG_HASH.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)
_W_OPP = _RNG_HASH.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)
_SYM_TABLES = []
for _k in range(4):
    _ro = np.rot90(_W_OWN, _k)
    _rp = np.rot90(_W_OPP, _k)
    for _wo, _wp in ((_ro, _rp), (np.fliplr(_ro), np.fliplr(_rp))):
        _SYM_TABLES.append((_wo.reshape(-1).tolist(), _wp.reshape(-1).tolist()))
_MASK64 = (1 << 64) - 1
_MIX = 0x9E3779B97F4A7C15


def d4_key(own_idxs: list[int], opp_idxs: list[int]) -> int:
    best = _MASK64
    for wo, wp in _SYM_TABLES:
        ho = 0
        for idx in own_idxs:
            ho = (ho + wo[idx]) & _MASK64
        hp = 0
        for idx in opp_idxs:
            hp = (hp + wp[idx]) & _MASK64
        h = ho ^ ((hp * _MIX) & _MASK64)
        if h < best:
            best = h
    return best


def load_excluded_keys(paths: list[str]) -> set[int]:
    excluded = set()
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        data = json.load(open(p, "r", encoding="utf-8"))
        entries = data.get("openings", data) if isinstance(data, dict) else data
        for item in entries:
            mvs = item.get("moves", item) if isinstance(item, dict) else item
            if not isinstance(mvs, list):
                continue
            pts = []
            for mv in mvs:
                if isinstance(mv, str) and "," in mv:
                    x, y = map(int, mv.split(","))
                    pts.append(y * 15 + x)
            for k in range(3, len(pts) + 1):
                b = pts[0:k:2]
                w = pts[1:k:2]
                own, opp = (b, w) if (k % 2 == 0) else (w, b)
                excluded.add(d4_key(own, opp))
    return excluded


RELABEL_CFG = """
logSearchInfo = false
logToStdout = false
nnMaxBatchSize = {batch_size}
nnCacheSizePowerOfTwo = 21
nnMutexPoolSizePowerOfTwo = 17
numAnalysisThreads = {analysis_threads}
numSearchThreadsPerAnalysisThread = 1
numNNServerThreadsPerModel = {nn_threads}
cudaUseFP16 = auto
cudaUseNHWC = auto
nnRandomize = false
rootNumSymmetriesToSample = 1
rootNoiseEnabled = false
rootPolicyTemperature = 1.0
rootPolicyTemperatureEarly = 1.0
winLossUtilityFactor = 1.0
cpuctExploration = 1.1
reportAnalysisWinratesAs = SIDETOMOVE
useGraphSearch = true
"""


def sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def pack_board_row(own_idxs: list[int], opp_idxs: list[int]) -> np.ndarray:
    planes = np.zeros((3, 225), dtype=np.uint8)
    planes[0, :] = 1
    if own_idxs:
        planes[1, own_idxs] = 1
    if opp_idxs:
        planes[2, opp_idxs] = 1
    return np.packbits(planes, axis=1, bitorder="big")


def clean_policy_arr(row: np.ndarray, min_prob: float, temp: float) -> np.ndarray:
    s = float(row.sum())
    if s <= 0.0:
        return np.zeros(225, dtype=np.int16)
    row = row / s
    top1 = int(np.argmax(row))
    if min_prob > 0.0:
        row[row < min_prob] = 0.0
        if row[top1] <= 0.0:
            row[top1] = 1.0
        row /= float(row.sum())
    if abs(temp - 1.0) > 1e-4:
        inv_t = 1.0 / temp
        pos = row > 0.0
        row[pos] = np.power(row[pos], inv_t)
        row /= float(row.sum())
    q = np.rint(row * 10000.0).astype(np.int16)
    if int(q.sum()) <= 0:
        q[top1] = 10000
    return q


def gpu_worker(gpu_id: int, items: list, args_dict: dict, ret_queue):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cfg_text = RELABEL_CFG.format(
        batch_size=args_dict["batch_size"],
        analysis_threads=args_dict["analysis_threads"],
        nn_threads=args_dict["nn_threads"],
    )
    with tempfile.NamedTemporaryFile("w", suffix=f"_g{gpu_id}.cfg", delete=False) as tf:
        tf.write(cfg_text)
        cfg_path = tf.name

    t_gpu = time.time()
    n_total = len(items)
    shard_size = args_dict["shard_size"]
    n_shards = (n_total + shard_size - 1) // shard_size
    written_rows = 0
    ab_cp_temp = float(args_dict["ab_cp_temp"])
    raw_pol_w = float(args_dict["raw_policy_weight"])
    raw_pol_max_top1 = float(args_dict["raw_policy_max_top1"])
    prefix = args_dict["shard_prefix"]

    try:
        proc = subprocess.Popen(
            [args_dict["katago"], "analysis", "-model", args_dict["model"], "-config", cfg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )

        for shard_idx in range(n_shards):
            s = shard_idx * shard_size
            e = min(n_total, s + shard_size)
            chunk = items[s:e]
            m = len(chunk)

            bin_arr = np.empty((m, 3, 29), dtype=np.uint8)
            gi_arr = np.zeros((m, 19), dtype=np.float32)
            gt_arr = np.zeros((m, 64), dtype=np.float32)
            pt_arr = np.zeros((m, 2, 226), dtype=np.int16)

            def writer(batch):
                buf = []
                for loc_i, (mv_bytes, _stm, _sc, _dp, _bd, _out, _pri) in enumerate(batch):
                    gtp_mvs = []
                    for k, cell in enumerate(mv_bytes):
                        y, x = divmod(cell, 15)
                        gtp_mvs.append(["B" if (k % 2 == 0) else "W", xy_to_gtp(x, y)])
                    req = {
                        "id": str(loc_i),
                        "rules": {"basicRule": "FREESTYLE"},
                        "boardXSize": 15,
                        "boardYSize": 15,
                        "moves": gtp_mvs,
                        "maxVisits": args_dict["visits"],
                        "includePolicy": True,
                    }
                    buf.append(json.dumps(req))
                    if len(buf) >= 1024:
                        proc.stdin.write("\n".join(buf) + "\n")
                        proc.stdin.flush()
                        buf.clear()
                if buf:
                    proc.stdin.write("\n".join(buf) + "\n")
                    proc.stdin.flush()

            wt = threading.Thread(target=writer, args=(chunk,), daemon=True)
            wt.start()

            got = 0
            valid_mask = np.zeros(m, dtype=bool)
            while got < m:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"GPU {gpu_id} KataGomo analysis exited unexpectedly")
                if not line.strip():
                    continue
                r = json.loads(line)
                if "error" in r:
                    got += 1
                    continue
                loc_i = int(r["id"])
                mv_bytes, stm_is_b, sc, dp, sc_bound, out_wld, _pri = chunk[loc_i]

                b_pts = list(mv_bytes[0::2])
                w_pts = list(mv_bytes[1::2])
                own = b_pts if stm_is_b else w_pts
                opp = w_pts if stm_is_b else b_pts
                bin_arr[loc_i] = pack_board_row(own, opp)
                gi_arr[loc_i, 5] = 1.0 if stm_is_b else -1.0

                ri = r["rootInfo"]
                mcts_wr = max(0.0, min(1.0, float(ri.get("winrate", 0.5))))
                move_infos = r.get("moveInfos", [])
                tot_v = sum(mi.get("visits", 0) for mi in move_infos)
                if tot_v > 0:
                    mcts_d = sum(mi.get("visits", 0) * float(mi.get("drawrate", 0.0)) for mi in move_infos) / float(tot_v)
                else:
                    mcts_d = 0.0
                # Clamp draw to [0, 2 * min(WR, 1 - WR)] so W + 0.5*D == mcts_wr holds identically.
                mcts_d = max(0.0, min(2.0 * min(mcts_wr, 1.0 - mcts_wr), mcts_d))
                mcts_w = mcts_wr - 0.5 * mcts_d
                mcts_l = 1.0 - mcts_wr - 0.5 * mcts_d

                # Calibrated v6 Value fusion (MCTS + AB(T_cp=260) + outcome).
                # Skip AB cp blending if `sc_bound` is an unresolved aspiration lower/upper bound ("L"/"U").
                ow, ol, od = out_wld
                is_exact_ab = (sc_bound not in ("L", "U"))
                if abs(sc) >= 20000 and is_exact_ab:
                    ab_w, ab_l, ab_d = (1.0, 0.0, 0.0) if sc > 0 else (0.0, 1.0, 0.0)
                    bw = 0.70 * ab_w + 0.30 * mcts_w
                    bl = 0.70 * ab_l + 0.30 * mcts_l
                    bd = 0.70 * ab_d + 0.30 * mcts_d
                elif dp > 0 and is_exact_ab:
                    wr_ab = sigmoid(sc / ab_cp_temp)
                    ab_d = mcts_d * (1.0 - abs(2.0 * wr_ab - 1.0))
                    ab_d = max(0.0, min(2.0 * min(wr_ab, 1.0 - wr_ab), ab_d))
                    ab_w = wr_ab - 0.5 * ab_d
                    ab_l = 1.0 - wr_ab - 0.5 * ab_d
                    bw = 0.65 * mcts_w + 0.25 * ab_w + 0.10 * ow
                    bl = 0.65 * mcts_l + 0.25 * ab_l + 0.10 * ol
                    bd = 0.65 * mcts_d + 0.25 * ab_d + 0.10 * od
                else:
                    bw = 0.85 * mcts_w + 0.15 * ow
                    bl = 0.85 * mcts_l + 0.15 * ol
                    bd = 0.85 * mcts_d + 0.15 * od
                bs = bw + bl + bd
                if bs > 0:
                    bw, bl, bd = bw / bs, bl / bs, bd / bs

                gt_arr[loc_i, 0:3] = (ow, ol, od)
                gt_arr[loc_i, 16:19] = (bw, bl, bd)
                gt_arr[loc_i, 25] = 1.0
                gt_arr[loc_i, 26] = 1.0

                # Adaptive Policy fusion: blend MCTS visits + raw NN prior on non-forced moves
                mcts_pol = np.zeros(225, dtype=np.float32)
                if tot_v > 0:
                    for mi in move_infos:
                        v = mi.get("visits", 0)
                        if v > 0:
                            cidx = gtp_to_xy_idx(mi["move"])
                            if cidx >= 0:
                                mcts_pol[cidx] = float(v) / float(tot_v)

                raw_pol = None
                if "policy" in r and len(r["policy"]) >= 225:
                    rp = np.array(r["policy"][:225], dtype=np.float32)
                    rp[rp < 0.0] = 0.0
                    rs = float(rp.sum())
                    if rs > 0.0:
                        raw_pol = rp / rs

                if float(mcts_pol.sum()) > 0.0:
                    top1_m = float(mcts_pol.max())
                    if raw_pol is not None and raw_pol_w > 0.0 and top1_m < raw_pol_max_top1:
                        pol_vec = (1.0 - raw_pol_w) * mcts_pol + raw_pol_w * raw_pol
                    else:
                        pol_vec = mcts_pol
                elif raw_pol is not None:
                    pol_vec = raw_pol
                else:
                    pol_vec = mcts_pol

                qpol = clean_policy_arr(pol_vec, args_dict["policy_min_prob"], args_dict["policy_temp"])
                if int(qpol.sum()) > 0:
                    pt_arr[loc_i, 0, :225] = qpol
                    valid_mask[loc_i] = True
                got += 1

            wt.join(timeout=60)
            if not np.all(valid_mask):
                bin_arr = bin_arr[valid_mask]
                gi_arr = gi_arr[valid_mask]
                gt_arr = gt_arr[valid_mask]
                pt_arr = pt_arr[valid_mask]

            out_path = os.path.join(args_dict["output_dir"], f"{prefix}_g{gpu_id}_{shard_idx:04d}.npz")
            np.savez_compressed(
                out_path,
                binaryInputNCHWPacked=bin_arr,
                globalInputNC=gi_arr,
                globalTargetsNC=gt_arr,
                policyTargetsNCMove=pt_arr,
            )
            written_rows += len(gt_arr)
            el = time.time() - t_gpu
            rate = written_rows / max(1e-6, el)
            eta_m = (n_total - written_rows) / max(1.0, rate) / 60.0
            print(
                f"  [GPU {gpu_id}] Shard {shard_idx+1}/{n_shards}: {written_rows:,}/{n_total:,} "
                f"({rate:.0f} pos/s, elapsed {el/60:.1f}m, ETA {eta_m:.1f}m) | "
                f"td4 W/L/D={gt_arr[:,16].mean():.3f}/{gt_arr[:,17].mean():.3f}/{gt_arr[:,18].mean():.3f}",
                flush=True,
            )

        proc.stdin.close()
        proc.wait(timeout=60)
    finally:
        try:
            os.remove(cfg_path)
        except OSError:
            pass

    ret_queue.put((gpu_id, written_rows, n_shards))


def main():
    ap = argparse.ArgumentParser(description="Multi-GPU relabeler for Momoku AB .jsonl.gz shards -> .npz")
    ap.add_argument("--input-dirs", nargs="+", required=True, help="One or more dirs with Momoku AB .jsonl.gz shards")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--katago", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu-ids", default="0", help="Comma-separated GPU IDs (e.g. 0,1,2,3)")
    ap.add_argument("--shard-prefix", default="ab_relabel")
    ap.add_argument("--visits", type=int, default=128, help="KataGomo MCTS visits per position (default 128)")
    ap.add_argument("--max-positions", type=int, default=0, help="Max unique positions to relabel (0=all)")
    ap.add_argument("--min-ply", type=int, default=5)
    ap.add_argument("--max-ply", type=int, default=80)
    ap.add_argument("--late-ply", type=int, default=55)
    ap.add_argument("--late-keep-prob", type=float, default=0.25)
    ap.add_argument("--ab-cp-temp", type=float, default=260.0)
    ap.add_argument("--raw-policy-weight", type=float, default=0.20)
    ap.add_argument("--raw-policy-max-top1", type=float, default=0.85)
    ap.add_argument("--policy-min-prob", type=float, default=0.005)
    ap.add_argument("--policy-temp", type=float, default=0.88)
    ap.add_argument("--shard-size", type=int, default=50000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--analysis-threads", type=int, default=128)
    ap.add_argument("--nn-threads", type=int, default=2)
    ap.add_argument("--exclude-json", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    excluded = load_excluded_keys(args.exclude_json)
    print(f"Loaded {len(excluded):,} excluded held-out D4 keys.", flush=True)

    files = []
    for d in args.input_dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "*.jsonl.gz"))))
    assert files, f"No .jsonl.gz files in {args.input_dirs}"
    print(f"Scanning {len(files):,} AB game shards across {len(args.input_dirs)} dir(s)...", flush=True)

    seen = set(excluded)
    items = []
    total_games = 0
    raw_plies = 0
    dedup_skipped = 0

    for fp in files:
        try:
            with gzip.open(fp, "rt", encoding="utf-8") as gz:
                for line in gz:
                    if not line.strip():
                        continue
                    g = json.loads(line)
                    total_games += 1
                    mvs = g["mv"]
                    op = int(g["op"])
                    scs = g["sc"]
                    dps = g["dp"]
                    bds = g.get("bd", [""] * len(scs))
                    w_game = g["w"]
                    matchup = g.get("m", "off_vs_off")

                    idxs = []
                    for s in mvs:
                        x, y = map(int, s.split(","))
                        idxs.append(y * 15 + x)

                    b_pts = idxs[0:op:2]
                    w_pts = idxs[1:op:2]
                    for step in range(len(scs)):
                        ply = op + step
                        if step > 0:
                            prev_ply = ply - 1
                            if prev_ply % 2 == 0:
                                b_pts.append(idxs[prev_ply])
                            else:
                                w_pts.append(idxs[prev_ply])

                        if ply < args.min_ply or ply > args.max_ply:
                            continue
                        if ply >= args.late_ply and rng.random() > args.late_keep_prob:
                            continue

                        raw_plies += 1
                        stm_is_b = (ply % 2 == 0)
                        own = b_pts if stm_is_b else w_pts
                        opp = w_pts if stm_is_b else b_pts
                        key = d4_key(own, opp)
                        if key in seen:
                            dedup_skipped += 1
                            continue
                        seen.add(key)

                        if w_game == "D":
                            out_wld = (0.0, 0.0, 1.0)
                        elif (w_game == "B" and stm_is_b) or (w_game == "W" and not stm_is_b):
                            out_wld = (1.0, 0.0, 0.0)
                        else:
                            out_wld = (0.0, 1.0, 0.0)

                        is_priority = 1 if ("v4" in matchup or "v5" in matchup or (8 <= ply <= 48)) else 0
                        sc_bd = bds[step] if step < len(bds) else ""
                        items.append((bytes(idxs[:ply]), stm_is_b, int(scs[step]), int(dps[step]), sc_bd, out_wld, is_priority))
        except Exception as e:
            print(f"WARN skipping corrupt shard {fp}: {e}", flush=True)

    print(
        f"Extracted {len(items):,} unique AB positions from {total_games:,} games "
        f"(raw_in_range={raw_plies:,}, d4_dedup_skipped={dedup_skipped:,}) in {time.time()-t0:.1f}s.",
        flush=True,
    )

    if args.max_positions > 0 and len(items) > args.max_positions:
        pri = [x for x in items if x[6] == 1]
        oth = [x for x in items if x[6] == 0]
        rng.shuffle(pri)
        rng.shuffle(oth)
        items = pri[: args.max_positions] if len(pri) >= args.max_positions else (pri + oth[: args.max_positions - len(pri)])
        rng.shuffle(items)
        print(f"Subsampled to {len(items):,} positions.", flush=True)
    else:
        rng.shuffle(items)

    del seen

    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip() != ""]
    n_gpus = len(gpu_ids)
    args_dict = vars(args)
    print(
        f"Launching {n_gpus} GPU worker(s) {gpu_ids} | visits={args.visits} | "
        f"T_cp={args.ab_cp_temp} | raw_pol_w={args.raw_policy_weight} | pol_temp={args.policy_temp}",
        flush=True,
    )

    t_run = time.time()
    ret_q = mp.Queue()
    procs = []
    for k, gid in enumerate(gpu_ids):
        sub = items[k::n_gpus]
        p = mp.Process(target=gpu_worker, args=(gid, sub, args_dict, ret_q))
        p.start()
        procs.append(p)

    tot_rows = 0
    tot_shards = 0
    for _ in gpu_ids:
        gid, r_cnt, s_cnt = ret_q.get()
        tot_rows += r_cnt
        tot_shards += s_cnt
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"GPU worker exited with code {p.exitcode}")

    el = time.time() - t_run
    print(
        f"RELABEL_ALL_DONE: wrote {tot_rows:,} rows across {tot_shards} shards to {args.output_dir} "
        f"in {el/60:.1f} min ({tot_rows/max(1e-6, el):.0f} pos/s aggregate).",
        flush=True,
    )


if __name__ == "__main__":
    main()
