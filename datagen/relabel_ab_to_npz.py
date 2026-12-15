#!/usr/bin/env python3
"""Multi-GPU KataGomo relabeler for Momoku Alpha-Beta selfplay (.jsonl.gz -> .npz).

Hardened v8 guarantees:
  - Whitelist exact AB score fusion: ONLY `record_version >= 2`, `bound == ""`,
    `depth > 0`, and `perturbed == 0` may blend AB cp into value targets.
  - Strict v2 schema enforcement: v2 records MUST supply `pt` (`{0,1}`), `bd`, `dp`, `sc`
    of equal length and `len(mv) == op + len(sc)` with valid non-overlapping coordinates.
  - Legacy v1 records lacking `bd` are tagged `"?"` (`legacy_unverified`) and skip AB cp fusion.
  - Correct STM sign in `globalInputNC[:, 5]`: Black = -1.0, White = +1.0.
  - Zero silent failure: raises immediately on KataGomo `error` responses, missing mandatory
    `rootInfo.winrate` / `rootInfo.currentPlayer`, non-zero KataGomo exit code, writer thread
    failure, read progress timeout, duplicate GPU IDs, or empty (0-row) output shards.
  - Unified drawrate calculation (matching `build_oracle_bench.py`) using visit-weighted
    average over moves that report `drawrate` + explicit missing/clamped diagnostics.
"""

import argparse
import glob
import gzip
import json
import math
import multiprocessing as mp
import os
import queue
import random
import subprocess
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
        if not p:
            continue
        if not os.path.exists(p):
            raise FileNotFoundError(f"Held-out exclusion file not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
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


def stm_global_input_value(stm_is_black: bool) -> float:
    """KataGomo / pytorch-nnue-trainer STM sign convention: Black = -1.0, White = +1.0."""
    return -1.0 if stm_is_black else 1.0


def is_trusted_exact_ab(
    record_version: int, sc_bound: str, depth: int, perturbed: int = 0
) -> bool:
    """Whitelist for AB cp value fusion: only v2 exact non-perturbed scores with depth > 0."""
    return (
        record_version >= 2
        and sc_bound == ""
        and depth > 0
        and perturbed == 0
    )


def extract_game_bound_array(g: dict) -> tuple[int, list[str], list[int]]:
    """Validate and extract (record_version, bounds, perturbed) from one AB game JSON.

    - Legacy v1 records lacking `bd` return `record_version=1`, `bd=["?"] * len(sc)`.
    - v2+ records MUST supply `bd`, `pt`, `dp` with exact length == `len(sc)` and `pt` in `{0, 1}`.
    - If `mv` and `op` are present, enforces `len(mv) == op + len(sc)`, valid non-overlapping
      coordinates in [0, 14], and `w` in `{"B", "W", "D"}`.
    """
    if "sc" not in g or "dp" not in g:
        raise ValueError("Malformed AB record: missing 'sc' or 'dp'")
    scs = g["sc"]
    dps = g["dp"]
    n = len(scs)
    if len(dps) != n:
        raise ValueError(f"Malformed AB record: len(dp)={len(dps)} != len(sc)={n}")

    if "w" in g and g["w"] not in ("B", "W", "D"):
        raise ValueError(f"Malformed AB record: invalid winner {g['w']!r}")

    if "mv" in g and "op" in g:
        mvs = g["mv"]
        op = int(g["op"])
        if op < 0 or len(mvs) != op + n:
            raise ValueError(f"Malformed AB record: len(mv)={len(mvs)} != op({op}) + len(sc)({n})")
        seen_cells = set()
        for sq in mvs:
            parts = str(sq).split(",")
            if len(parts) != 2:
                raise ValueError(f"Malformed AB coordinate: {sq!r}")
            x, y = int(parts[0]), int(parts[1])
            if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
                raise ValueError(f"Out-of-bounds AB coordinate: {(x, y)}")
            cell = y * BOARD_SIZE + x
            if cell in seen_cells:
                raise ValueError(f"Duplicate AB move at cell {cell}")
            seen_cells.add(cell)

    rec_ver = int(g.get("v", 1))
    pts = g.get("pt")
    if rec_ver >= 2:
        if pts is None:
            raise ValueError("Malformed v2 AB record: missing required 'pt' perturbation array")
        if "bd" not in g or g["bd"] is None:
            raise ValueError("Malformed v2 AB record: missing required 'bd' bound array")

    if pts is None:
        pts_list = [0] * n
    else:
        if len(pts) != n:
            raise ValueError(f"Malformed AB record: len(pt)={len(pts)} != len(sc)={n}")
        pts_list = [int(x) for x in pts]
        if any(v not in (0, 1) for v in pts_list):
            raise ValueError("Malformed AB record: 'pt' values must be in {0, 1}")

    if "bd" not in g or g["bd"] is None:
        return 1, ["?"] * n, pts_list

    bds = g["bd"]
    if len(bds) != n:
        raise ValueError(f"Malformed AB record: len(bd)={len(bds)} != len(sc)={n}")

    return rec_ver, [str(x) for x in bds], pts_list


def parse_katagomo_wdl(ri: dict, move_infos: list[dict], expected_stm: str) -> tuple[float, float, float, dict]:
    """Unified strict KataGomo WDL parser shared between relabel and oracle pipelines.

    Requires `rootInfo.currentPlayer == expected_stm` and finite `rootInfo.winrate`.
    Computes visit-weighted drawrate strictly over moves that report `drawrate` (so missing
    drawrate on some moves does not get diluted as 0.0).
    """
    got_player = ri.get("currentPlayer")
    if got_player is None:
        raise ValueError("KataGomo response missing mandatory rootInfo.currentPlayer")
    if got_player != expected_stm:
        raise ValueError(f"KataGomo STM mismatch: expected {expected_stm}, got {got_player}")

    if "winrate" not in ri:
        raise ValueError("KataGomo response missing mandatory rootInfo.winrate")
    wr = float(ri["winrate"])
    if not math.isfinite(wr) or wr < -1e-4 or wr > 1.0 + 1e-4:
        raise ValueError(f"Invalid KataGomo winrate: {wr}")
    wr = max(0.0, min(1.0, wr))

    total_v = sum(int(m.get("visits", 0)) for m in move_infos)
    missing_moves = 0
    if "drawrate" in ri:
        raw_d = float(ri["drawrate"])
        source = "root_drawrate"
    elif total_v > 0:
        acc_d = 0.0
        v_with_dr = 0
        for m in move_infos:
            v = int(m.get("visits", 0))
            if v <= 0:
                continue
            if "drawrate" in m:
                acc_d += v * float(m["drawrate"])
                v_with_dr += v
            else:
                missing_moves += 1
        if v_with_dr == 0:
            raw_d = 0.0
            source = "missing_all_move_drawrate"
        elif missing_moves > 0:
            raw_d = acc_d / float(v_with_dr)
            source = "moveInfos_partial_drawrate"
        else:
            raw_d = acc_d / float(total_v)
            source = "moveInfos_weighted_drawrate"
    else:
        raw_d = 0.0
        source = "missing_zero_visits"

    if not math.isfinite(raw_d):
        raise ValueError(f"Non-finite KataGomo drawrate: {raw_d}")
    max_d = 2.0 * min(wr, 1.0 - wr)
    clamped_d = max(0.0, min(max_d, raw_d))
    clamped = abs(clamped_d - raw_d) > 1e-7
    w = wr - 0.5 * clamped_d
    l = 1.0 - wr - 0.5 * clamped_d
    diag = {
        "source": source,
        "missing_moves": missing_moves,
        "clamped": clamped,
        "raw_draw": raw_d,
        "abs_draw_corr": abs(clamped_d - raw_d),
    }
    return w, l, clamped_d, diag


def fuse_ab_mcts_value(
    mcts_w: float,
    mcts_l: float,
    mcts_d: float,
    out_wld: tuple[float, float, float],
    sc: int,
    dp: int,
    sc_bound: str,
    record_version: int,
    perturbed: int,
    ab_cp_temp: float,
) -> tuple[float, float, float]:
    """Fuse MCTS WLD, optional verified exact AB score, and game outcome."""
    ow, ol, od = out_wld
    exact_ab = is_trusted_exact_ab(record_version, sc_bound, dp, perturbed)
    if abs(sc) >= 20000 and exact_ab:
        ab_w, ab_l, ab_d = (1.0, 0.0, 0.0) if sc > 0 else (0.0, 1.0, 0.0)
        bw = 0.70 * ab_w + 0.30 * mcts_w
        bl = 0.70 * ab_l + 0.30 * mcts_l
        bd = 0.70 * ab_d + 0.30 * mcts_d
    elif dp > 0 and exact_ab:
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
    if not (math.isfinite(bw) and math.isfinite(bl) and math.isfinite(bd)) or bs <= 0.0:
        raise ValueError(f"Non-finite or zero fused WLD: {(bw, bl, bd)}")
    return bw / bs, bl / bs, bd / bs


def pack_board_row(own_idxs: list[int], opp_idxs: list[int]) -> np.ndarray:
    planes = np.zeros((3, 225), dtype=np.uint8)
    planes[0, :] = 1
    if own_idxs:
        planes[1, own_idxs] = 1
    if opp_idxs:
        planes[2, opp_idxs] = 1
    return np.packbits(planes, axis=1, bitorder="big")


def clean_policy_arr(
    row: np.ndarray,
    occ_mask: np.ndarray,
    min_prob: float,
    temp: float,
    policy_sum: int = 30000,
) -> np.ndarray:
    """Mask occupied cells, apply optional min_prob/temp, and quantize by largest remainder."""
    if not np.isfinite(row).all() or float(row.min()) < 0.0:
        return np.zeros(225, dtype=np.int16)
    p = row.astype(np.float64, copy=True)
    p[occ_mask] = 0.0
    s = float(p.sum())
    if not math.isfinite(s) or s <= 0.0:
        return np.zeros(225, dtype=np.int16)
    p /= s
    if min_prob > 0.0:
        max_p = float(np.where(occ_mask, -1.0, p).max())
        keep = (~occ_mask) & ((p >= min_prob) | ((max_p > 0.0) & (p >= max_p - 1e-12)))
        p = np.where(keep, p, 0.0)
        ps = float(p.sum())
        if ps <= 0.0:
            return np.zeros(225, dtype=np.int16)
        p /= ps
    if abs(temp - 1.0) > 1e-4:
        inv_t = 1.0 / temp
        pos = (~occ_mask) & (p > 0.0)
        p[pos] = np.power(p[pos], inv_t)
        p[~pos] = 0.0
        ps = float(p.sum())
        if ps <= 0.0:
            return np.zeros(225, dtype=np.int16)
        p /= ps

    legal_pos = (~occ_mask) & (p > 0.0)
    if not np.any(legal_pos):
        return np.zeros(225, dtype=np.int16)

    scaled = p * float(policy_sum)
    floored = np.floor(scaled).astype(np.int32)
    floored[occ_mask] = 0
    rem = int(policy_sum - int(floored.sum()))
    if rem > 0:
        frac = np.where(legal_pos, scaled - floored, -1.0)
        for idx in np.argsort(-frac, kind="mergesort")[:rem]:
            if not legal_pos[idx]:
                break
            floored[idx] += 1
    elif rem < 0:
        frac = np.where((~occ_mask) & (floored > 0), scaled - floored, 2.0)
        for idx in np.argsort(frac, kind="mergesort")[:-rem]:
            if floored[idx] > 0:
                floored[idx] -= 1

    q = floored.astype(np.int16)
    if int(q.sum()) != policy_sum or int(q[occ_mask].sum()) != 0 or int(q.min()) < 0:
        return np.zeros(225, dtype=np.int16)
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
    policy_sum = int(args_dict["policy_sum"])
    resp_timeout = float(args_dict.get("response_timeout", 120.0))
    prefix = args_dict["shard_prefix"]

    diag = {
        "requested_rows": n_total,
        "responded_rows": 0,
        "written_rows": 0,
        "rejected_rows": 0,
        "drawrate_missing_rows": 0,
        "draw_clamped_rows": 0,
        "abs_draw_corr_sum": 0.0,
        "exact_ab_fused_rows": 0,
        "legacy_or_bound_ab_rows": 0,
    }

    proc = None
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

        resp_q: queue.Queue[str | None] = queue.Queue(maxsize=4096)

        def _reader(stream, q_out):
            try:
                for ln in stream:
                    q_out.put(ln)
            finally:
                q_out.put(None)

        rt = threading.Thread(target=_reader, args=(proc.stdout, resp_q), daemon=True)
        rt.start()

        for shard_idx in range(n_shards):
            s = shard_idx * shard_size
            e = min(n_total, s + shard_size)
            chunk = items[s:e]
            m = len(chunk)

            bin_arr = np.empty((m, 3, 29), dtype=np.uint8)
            gi_arr = np.zeros((m, 19), dtype=np.float32)
            gt_arr = np.zeros((m, 64), dtype=np.float32)
            pt_arr = np.zeros((m, 2, 226), dtype=np.int16)

            req_prefix = f"g{gpu_id}_s{shard_idx}_"
            expected_ids = {f"{req_prefix}{loc_i}": loc_i for loc_i in range(m)}
            seen_ids: set[str] = set()
            writer_err: list[BaseException] = []

            def writer(batch):
                try:
                    buf = []
                    for loc_i, item in enumerate(batch):
                        mv_bytes = item[0]
                        gtp_mvs = []
                        for k, cell in enumerate(mv_bytes):
                            y, x = divmod(cell, 15)
                            gtp_mvs.append(["B" if (k % 2 == 0) else "W", xy_to_gtp(x, y)])
                        req = {
                            "id": f"{req_prefix}{loc_i}",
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
                except BaseException as exc:
                    writer_err.append(exc)

            wt = threading.Thread(target=writer, args=(chunk,), daemon=True)
            wt.start()

            valid_mask = np.zeros(m, dtype=bool)
            while len(seen_ids) < m:
                if writer_err:
                    raise RuntimeError(f"GPU {gpu_id} writer thread failed: {writer_err[0]}") from writer_err[0]
                try:
                    line = resp_q.get(timeout=resp_timeout)
                except queue.Empty as exc:
                    raise TimeoutError(
                        f"GPU {gpu_id} shard {shard_idx} timed out after {resp_timeout:.1f}s "
                        f"({len(seen_ids)}/{m} responses received)"
                    ) from exc
                if line is None:
                    raise RuntimeError(
                        f"GPU {gpu_id} KataGomo analysis exited unexpectedly "
                        f"({len(seen_ids)}/{m} responses received)"
                    )
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = str(r.get("id", ""))
                if rid not in expected_ids:
                    raise RuntimeError(f"GPU {gpu_id} received unexpected response id={rid!r} for shard {shard_idx}")
                if rid in seen_ids:
                    raise RuntimeError(f"GPU {gpu_id} received duplicate response id={rid!r}")
                seen_ids.add(rid)
                diag["responded_rows"] += 1

                if "error" in r:
                    raise RuntimeError(f"GPU {gpu_id} KataGomo error on {rid}: {r['error']}")

                loc_i = expected_ids[rid]
                mv_bytes, stm_is_b, sc, dp, sc_bound, rec_ver, pt_flag, out_wld, _pri = chunk[loc_i]

                ri = r.get("rootInfo")
                if not isinstance(ri, dict):
                    raise ValueError(f"GPU {gpu_id} response {rid} missing rootInfo")
                exp_player = "B" if stm_is_b else "W"
                move_infos = r.get("moveInfos", [])
                mcts_w, mcts_l, mcts_d, wdl_diag = parse_katagomo_wdl(ri, move_infos, exp_player)
                if wdl_diag["missing_moves"] > 0 or wdl_diag["source"].startswith("missing_"):
                    diag["drawrate_missing_rows"] += 1
                if wdl_diag["clamped"]:
                    diag["draw_clamped_rows"] += 1
                    diag["abs_draw_corr_sum"] += wdl_diag["abs_draw_corr"]

                b_pts = list(mv_bytes[0::2])
                w_pts = list(mv_bytes[1::2])
                own = b_pts if stm_is_b else w_pts
                opp = w_pts if stm_is_b else b_pts
                occ_mask = np.zeros(225, dtype=bool)
                if b_pts:
                    occ_mask[b_pts] = True
                if w_pts:
                    occ_mask[w_pts] = True

                bin_arr[loc_i] = pack_board_row(own, opp)
                gi_arr[loc_i, 5] = stm_global_input_value(stm_is_b)

                if is_trusted_exact_ab(rec_ver, sc_bound, dp, pt_flag):
                    diag["exact_ab_fused_rows"] += 1
                else:
                    diag["legacy_or_bound_ab_rows"] += 1

                bw, bl, bd = fuse_ab_mcts_value(
                    mcts_w, mcts_l, mcts_d, out_wld, sc, dp, sc_bound, rec_ver, pt_flag, ab_cp_temp
                )

                ow, ol, od = out_wld
                gt_arr[loc_i, 0:3] = (ow, ol, od)
                gt_arr[loc_i, 16:19] = (bw, bl, bd)
                gt_arr[loc_i, 25] = 1.0
                gt_arr[loc_i, 26] = 1.0

                tot_v = sum(int(mi.get("visits", 0)) for mi in move_infos)
                mcts_pol = np.zeros(225, dtype=np.float32)
                if tot_v > 0:
                    for mi in move_infos:
                        v = int(mi.get("visits", 0))
                        if v > 0:
                            cidx = gtp_to_xy_idx(mi["move"])
                            if cidx >= 0 and not occ_mask[cidx]:
                                mcts_pol[cidx] = float(v) / float(tot_v)

                raw_pol = None
                if "policy" in r and len(r["policy"]) >= 225:
                    rp = np.array(r["policy"][:225], dtype=np.float32)
                    if np.isfinite(rp).all():
                        rp[rp < 0.0] = 0.0
                        rp[occ_mask] = 0.0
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

                qpol = clean_policy_arr(
                    pol_vec, occ_mask, args_dict["policy_min_prob"], args_dict["policy_temp"], policy_sum=policy_sum
                )
                if int(qpol.sum()) == policy_sum:
                    pt_arr[loc_i, 0, :225] = qpol
                    valid_mask[loc_i] = True
                else:
                    diag["rejected_rows"] += 1

            wt.join(timeout=60)
            if writer_err:
                raise RuntimeError(f"GPU {gpu_id} writer thread failed: {writer_err[0]}") from writer_err[0]
            if len(seen_ids) != m:
                raise RuntimeError(f"GPU {gpu_id} shard {shard_idx}: expected {m} responses, got {len(seen_ids)}")

            if not np.all(valid_mask):
                bin_arr = bin_arr[valid_mask]
                gi_arr = gi_arr[valid_mask]
                gt_arr = gt_arr[valid_mask]
                pt_arr = pt_arr[valid_mask]

            if len(gt_arr) == 0:
                raise RuntimeError(
                    f"GPU {gpu_id} shard {shard_idx} produced 0 valid rows out of {m} requested; refusing to write empty NPZ."
                )

            tmp_path = os.path.join(args_dict["output_dir"], f"{prefix}_g{gpu_id}_{shard_idx:04d}.tmp.npz")
            out_path = os.path.join(args_dict["output_dir"], f"{prefix}_g{gpu_id}_{shard_idx:04d}.npz")
            np.savez_compressed(
                tmp_path,
                binaryInputNCHWPacked=bin_arr,
                globalInputNC=gi_arr,
                globalTargetsNC=gt_arr,
                policyTargetsNCMove=pt_arr,
            )
            os.replace(tmp_path, out_path)
            written_rows += len(gt_arr)
            diag["written_rows"] = written_rows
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
        rc = proc.wait(timeout=60)
        if rc != 0:
            raise RuntimeError(f"GPU {gpu_id} KataGomo analysis exited with non-zero code {rc}")
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        try:
            os.remove(cfg_path)
        except OSError:
            pass

    ret_queue.put((gpu_id, written_rows, n_shards, diag))


def main():
    ap = argparse.ArgumentParser(description="Multi-GPU relabeler for Momoku AB .jsonl.gz shards -> .npz")
    ap.add_argument("--input-dirs", nargs="+", required=True, help="One or more dirs with Momoku AB .jsonl.gz shards")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--katago", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu-ids", default="0", help="Comma-separated unique GPU IDs (e.g. 0,1,2,3)")
    ap.add_argument("--shard-prefix", default="ab_relabel")
    ap.add_argument("--visits", type=int, default=128, help="KataGomo MCTS visits per position (default 128)")
    ap.add_argument("--max-positions", type=int, default=0, help="Max unique positions to relabel (0=all)")
    ap.add_argument("--min-ply", type=int, default=5)
    ap.add_argument("--max-ply", type=int, default=80)
    ap.add_argument("--late-ply", type=int, default=55)
    ap.add_argument("--late-keep-prob", type=float, default=0.25)
    ap.add_argument("--ab-cp-temp", type=float, default=260.0)
    ap.add_argument("--raw-policy-weight", type=float, default=0.0, help="Default 0.0 (keep pure MCTS before KD blend)")
    ap.add_argument("--raw-policy-max-top1", type=float, default=0.85)
    ap.add_argument("--policy-min-prob", type=float, default=0.0)
    ap.add_argument("--policy-temp", type=float, default=1.0)
    ap.add_argument("--policy-sum", type=int, default=30000)
    ap.add_argument("--response-timeout", type=float, default=120.0)
    ap.add_argument("--shard-size", type=int, default=50000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--analysis-threads", type=int, default=128)
    ap.add_argument("--nn-threads", type=int, default=2)
    ap.add_argument("--exclude-json", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip() != ""]
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"--gpu-ids must be a non-empty list of unique GPU IDs, got {args.gpu_ids!r}")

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
    rejected_games = 0
    legacy_games = 0
    raw_plies = 0
    dedup_skipped = 0

    for fp in files:
        try:
            with gzip.open(fp, "rt", encoding="utf-8") as gz:
                for line in gz:
                    if not line.strip():
                        continue
                    try:
                        g = json.loads(line)
                        total_games += 1
                        rec_ver, bds, pts_arr = extract_game_bound_array(g)
                    except (ValueError, KeyError, json.JSONDecodeError):
                        rejected_games += 1
                        continue
                    if rec_ver < 2:
                        legacy_games += 1

                    mvs = g["mv"]
                    op = int(g["op"])
                    scs = g["sc"]
                    dps = g["dp"]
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

                        is_priority = 1 if ("cand" in matchup or "v4" in matchup or "v5" in matchup or (8 <= ply <= 48)) else 0
                        items.append(
                            (
                                bytes(idxs[:ply]),
                                stm_is_b,
                                int(scs[step]),
                                int(dps[step]),
                                bds[step],
                                rec_ver,
                                pts_arr[step],
                                out_wld,
                                is_priority,
                            )
                        )
        except Exception as e:
            print(f"WARN skipping corrupt shard {fp}: {e}", flush=True)

    print(
        f"Extracted {len(items):,} unique AB positions from {total_games:,} games "
        f"(legacy_unverified={legacy_games:,}, rejected_malformed={rejected_games:,}, "
        f"raw_in_range={raw_plies:,}, d4_dedup_skipped={dedup_skipped:,}) in {time.time()-t0:.1f}s.",
        flush=True,
    )

    if args.max_positions > 0 and len(items) > args.max_positions:
        pri = [x for x in items if x[8] == 1]
        oth = [x for x in items if x[8] == 0]
        rng.shuffle(pri)
        rng.shuffle(oth)
        items = pri[: args.max_positions] if len(pri) >= args.max_positions else (pri + oth[: args.max_positions - len(pri)])
        rng.shuffle(items)
        print(f"Subsampled to {len(items):,} positions.", flush=True)
    else:
        rng.shuffle(items)

    del seen

    n_gpus = len(gpu_ids)
    args_dict = vars(args)
    print(
        f"Launching {n_gpus} GPU worker(s) {gpu_ids} | visits={args.visits} | "
        f"T_cp={args.ab_cp_temp} | raw_pol_w={args.raw_policy_weight} | pol_sum={args.policy_sum}",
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
    received = 0
    agg_diag = {}
    while received < len(gpu_ids):
        try:
            gid, r_cnt, s_cnt, w_diag = ret_q.get(timeout=5.0)
            tot_rows += r_cnt
            tot_shards += s_cnt
            received += 1
            for k, v in w_diag.items():
                agg_diag[k] = agg_diag.get(k, 0) + v
        except queue.Empty:
            for p in procs:
                if not p.is_alive() and p.exitcode not in (0, None):
                    for q_p in procs:
                        if q_p.is_alive():
                            q_p.terminate()
                    raise RuntimeError(f"GPU worker pid={p.pid} died with exit code {p.exitcode}")

    for p in procs:
        p.join(timeout=30)
        if p.exitcode != 0:
            raise RuntimeError(f"GPU worker exited with code {p.exitcode}")

    el = time.time() - t_run
    print(
        f"RELABEL_ALL_DONE: wrote {tot_rows:,} rows across {tot_shards} shards to {args.output_dir} "
        f"in {el/60:.1f} min ({tot_rows/max(1e-6, el):.0f} pos/s aggregate). diag={json.dumps(agg_diag)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
