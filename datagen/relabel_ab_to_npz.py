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
from datetime import datetime, timezone
import glob
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import random
import shutil
import signal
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


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_excluded_jsonl_keys(paths: list[str]) -> set[int]:
    """Load D4 canonical keys from held-out JSONL benchmarks (e.g. oracle_bench_1600.jsonl)."""
    excluded: set[int] = set()
    for p in paths:
        if not p:
            continue
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Held-out exclusion JSONL not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "moves" in obj:
                    mvs = obj["moves"]
                elif "move_list" in obj:
                    mvs = obj["move_list"]
                else:
                    continue
                if not isinstance(mvs, list):
                    raise ValueError(f"Holdout JSONL {p} has non-list moves field: {mvs!r}")
                pts: list[int] = []
                for mv in mvs:
                    if isinstance(mv, str) and "," in mv:
                        x, y = map(int, mv.split(","))
                        pts.append(y * BOARD_SIZE + x)
                    elif isinstance(mv, str):
                        cidx = gtp_to_xy_idx(mv)
                        if cidx < 0:
                            raise ValueError(f"Holdout JSONL {p} contains unparseable GTP move {mv!r}")
                        pts.append(cidx)
                    elif isinstance(mv, (list, tuple)) and len(mv) == 2:
                        pts.append(int(mv[1]) * BOARD_SIZE + int(mv[0]))
                    elif _is_strict_int(mv):
                        pts.append(mv)
                    else:
                        raise ValueError(f"Holdout JSONL {p} contains unparseable move {mv!r}")
                if not pts:
                    continue
                b = pts[0::2]
                w = pts[1::2]
                own, opp = (b, w) if (len(pts) % 2 == 0) else (w, b)
                excluded.add(d4_key(own, opp))
    return excluded


def _dirs_overlap(dir_a: str, dir_b: str) -> bool:
    ra = os.path.realpath(os.path.abspath(dir_a))
    rb = os.path.realpath(os.path.abspath(dir_b))
    if ra == rb:
        return True
    return ra.startswith(rb + os.sep) or rb.startswith(ra + os.sep)


def select_input_shards(input_dirs: list[str], shard_start: int = 0, shard_end: int = 0) -> list[str]:
    """Collect deterministically sorted `.jsonl.gz` shards and apply optional fail-closed `[shard_start, shard_end)` slice."""
    if not _is_strict_int(shard_start) or shard_start < 0:
        raise ValueError(f"--shard-start must be a non-negative integer, got {shard_start!r}")
    if not _is_strict_int(shard_end) or shard_end < 0:
        raise ValueError(f"--shard-end must be a non-negative integer (0=all), got {shard_end!r}")
    if shard_end > 0 and shard_end <= shard_start:
        raise ValueError(f"--shard-end ({shard_end}) must be > --shard-start ({shard_start})")
    files: list[str] = []
    for d in input_dirs:
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Input directory not found: {d}")
        files.extend(
            sorted(
                os.path.join(d, fn)
                for fn in os.listdir(d)
                if fn.lower().endswith(".jsonl.gz") and os.path.isfile(os.path.join(d, fn))
            )
        )
    if not files:
        raise FileNotFoundError(f"No .jsonl.gz files in {input_dirs}")
    if shard_start >= len(files):
        raise ValueError(f"--shard-start ({shard_start}) >= total input shards ({len(files)})")
    if shard_end > len(files):
        raise ValueError(f"--shard-end ({shard_end}) > total input shards ({len(files)})")
    return files[shard_start:shard_end] if shard_end > 0 else files[shard_start:]


RELABEL_CFG = """
logSearchInfo = false
logToStdout = false
nnMaxBatchSize = {batch_size}
nnCacheSizePowerOfTwo = {nn_cache_power}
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


def _is_strict_int(x) -> bool:
    return type(x) is int


def extract_game_bound_array(g: dict) -> tuple[int, list[str], list[int]]:
    """Validate and extract (record_version, bounds, perturbed) from one AB game JSON.

    - Legacy v1 records lacking `bd` return `record_version=1`, `bd=["?"] * len(sc)`.
    - v2+ records MUST supply `mv`, `op`, `w`, `bd`, `pt`, `dp`, `sc` with strict integer types
      (`type(x) is int`, rejecting floats like `0.9` or booleans), exact lengths, `pt` in `{0, 1}`,
      `len(mv) == op + len(sc)`, valid non-overlapping coordinates in `[0, 14]`, and `w` in `{"B", "W", "D"}`.
    """
    if "sc" not in g or "dp" not in g:
        raise ValueError("Malformed AB record: missing 'sc' or 'dp'")
    scs = g["sc"]
    dps = g["dp"]
    if not isinstance(scs, list) or not isinstance(dps, list):
        raise ValueError("Malformed AB record: 'sc' and 'dp' must be lists")
    n = len(scs)
    if len(dps) != n:
        raise ValueError(f"Malformed AB record: len(dp)={len(dps)} != len(sc)={n}")
    if any(not _is_strict_int(x) for x in scs):
        raise ValueError("Malformed AB record: 'sc' elements must be strict integers")
    if any(not _is_strict_int(x) for x in dps):
        raise ValueError("Malformed AB record: 'dp' elements must be strict integers")

    raw_ver = g.get("v", 1)
    if not _is_strict_int(raw_ver) or raw_ver < 1:
        raise ValueError(f"Malformed AB record: invalid version v={raw_ver!r}")
    rec_ver = raw_ver

    if rec_ver >= 2:
        for req_key in ("mv", "op", "w", "bd", "pt"):
            if req_key not in g or g[req_key] is None:
                raise ValueError(f"Malformed v2 AB record: missing required {req_key!r}")

    if "w" in g and g["w"] not in ("B", "W", "D"):
        raise ValueError(f"Malformed AB record: invalid winner {g['w']!r}")

    if "mv" in g or "op" in g:
        if "mv" not in g or "op" not in g:
            raise ValueError("Malformed AB record: 'mv' and 'op' must both be present")
        mvs = g["mv"]
        raw_op = g["op"]
        if not isinstance(mvs, list) or not _is_strict_int(raw_op) or raw_op < 0:
            raise ValueError(f"Malformed AB record: invalid 'mv' or 'op'={raw_op!r}")
        op = raw_op
        if len(mvs) != op + n:
            raise ValueError(f"Malformed AB record: len(mv)={len(mvs)} != op({op}) + len(sc)({n})")
        seen_cells = set()
        for sq in mvs:
            if not isinstance(sq, str):
                raise ValueError(f"Malformed AB coordinate: {sq!r}")
            parts = sq.split(",")
            if len(parts) != 2:
                raise ValueError(f"Malformed AB coordinate: {sq!r}")
            x, y = int(parts[0]), int(parts[1])
            if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
                raise ValueError(f"Out-of-bounds AB coordinate: {(x, y)}")
            cell = y * BOARD_SIZE + x
            if cell in seen_cells:
                raise ValueError(f"Duplicate AB move at cell {cell}")
            seen_cells.add(cell)

    pts = g.get("pt")
    if pts is None:
        pts_list = [0] * n
    else:
        if not isinstance(pts, list) or len(pts) != n:
            raise ValueError(f"Malformed AB record: len(pt)={len(pts) if isinstance(pts, list) else type(pts)} != len(sc)={n}")
        if any(not (_is_strict_int(x) and x in (0, 1)) for x in pts):
            raise ValueError("Malformed AB record: 'pt' values must be strict int in {0, 1}")
        pts_list = list(pts)

    if "bd" not in g or g["bd"] is None:
        return 1, ["?"] * n, pts_list

    bds = g["bd"]
    if not isinstance(bds, list) or len(bds) != n:
        raise ValueError(f"Malformed AB record: len(bd)={len(bds) if isinstance(bds, list) else type(bds)} != len(sc)={n}")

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
    if not _is_strict_int(policy_sum) or policy_sum < 1 or policy_sum > 32767:
        raise ValueError(f"policy_sum must be an int in [1, 32767], got {policy_sum!r}")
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


def _publish_staged_batch_with_rollback(staged_pairs: list[tuple[str, str]]) -> set[str]:
    """Publish staged shards into output_dir with best-effort rollback preserving staged files on failure."""
    published_pairs: list[tuple[str, str]] = []
    backups: list[tuple[str, str]] = []
    try:
        for src_p, dst_p in staged_pairs:
            if os.path.exists(dst_p):
                bak_p = dst_p + ".rollback_bak"
                os.replace(dst_p, bak_p)
                backups.append((bak_p, dst_p))
            os.replace(src_p, dst_p)
            published_pairs.append((src_p, dst_p))
    except BaseException:
        for src_p, dst_p in reversed(published_pairs):
            try:
                if os.path.exists(dst_p):
                    try:
                        os.replace(dst_p, src_p)
                    except OSError:
                        os.remove(dst_p)
            except OSError:
                pass
        for bak_p, dst_p in reversed(backups):
            try:
                if os.path.exists(bak_p):
                    os.replace(bak_p, dst_p)
            except OSError:
                pass
        raise
    else:
        for bak_p, _ in backups:
            try:
                if os.path.exists(bak_p):
                    os.remove(bak_p)
            except OSError:
                pass
    return {os.path.realpath(d) for _, d in published_pairs}


def _validate_staged_shard(path: str, expected_max_rows: int) -> tuple[bool, int, np.ndarray]:
    """Validate an existing `.npz.staged` checkpoint shard before skipping it on resume."""
    zeros = np.zeros(3, dtype=np.float64)
    if not os.path.isfile(path):
        return False, 0, zeros
    try:
        with np.load(path) as z:
            for req in ("binaryInputNCHWPacked", "globalInputNC", "globalTargetsNC", "policyTargetsNCMove"):
                if req not in z:
                    return False, 0, zeros
            bn = z["binaryInputNCHWPacked"]
            gi = z["globalInputNC"]
            gt = z["globalTargetsNC"]
            pt = z["policyTargetsNCMove"]
            n = int(len(gt))
            if n <= 0 or n > expected_max_rows:
                return False, 0, zeros
            if len(bn) != n or len(gi) != n or len(pt) != n:
                return False, 0, zeros
            wld = gt[:, 16:19].astype(np.float64, copy=False)
            if not np.isfinite(wld).all() or float(wld.min()) < -1e-5:
                return False, 0, zeros
            wld_sum = wld.sum(axis=0, dtype=np.float64)
            return True, n, wld_sum
    except Exception:
        return False, 0, zeros


def extract_ab_items(
    files: list[str],
    *,
    excluded: set[int],
    min_ply: int,
    max_ply: int,
    late_ply: int,
    late_keep_prob: float,
    drop_draw_cap: bool,
    min_ab_record_version: int,
    skip_corrupt_shards: bool,
    rng: random.Random,
) -> tuple[list[tuple], list[list[tuple]], dict[str, int]]:
    """Scan AB `.jsonl.gz` shards into deduplicated items + per-game groups."""
    seen = set(excluded)
    items: list[tuple] = []
    game_groups: list[list[tuple]] = []
    stats = {
        "total_games": 0,
        "rejected_games": 0,
        "legacy_games": 0,
        "dropped_draw_cap_games": 0,
        "dropped_draw_cap_rows": 0,
        "raw_plies": 0,
        "dedup_skipped": 0,
    }

    for fp in files:
        file_items: list[tuple] = []
        file_groups: list[list[tuple]] = []
        file_keys: set[int] = set()
        file_games = 0
        file_rejected = 0
        file_legacy = 0
        file_dc_games = 0
        file_dc_rows = 0
        file_raw_plies = 0
        file_dedup = 0
        try:
            with gzip.open(fp, "rt", encoding="utf-8") as gz:
                for line in gz:
                    if not line.strip():
                        continue
                    try:
                        g = json.loads(line)
                    except json.JSONDecodeError:
                        file_rejected += 1
                        continue
                    if not isinstance(g, dict):
                        file_rejected += 1
                        continue
                    file_games += 1
                    if drop_draw_cap and str(g.get("end", "other")) == "draw_cap":
                        file_dc_games += 1
                        scs_dc = g.get("sc")
                        file_dc_rows += len(scs_dc) if isinstance(scs_dc, list) else 0
                        continue
                    if min_ab_record_version >= 2:
                        raw_v = g.get("v")
                        if not _is_strict_int(raw_v) or raw_v < min_ab_record_version:
                            raise ValueError(
                                f"AB shard {fp} contains record_version={raw_v!r} < "
                                f"min_ab_record_version={min_ab_record_version} (fail-closed)"
                            )
                    try:
                        rec_ver, bds, pts_arr = extract_game_bound_array(g)
                    except (ValueError, KeyError):
                        file_rejected += 1
                        continue
                    if rec_ver < min_ab_record_version:
                        raise ValueError(
                            f"AB shard {fp} contains extracted record_version={rec_ver} < "
                            f"min_ab_record_version={min_ab_record_version} (fail-closed)"
                        )
                    if rec_ver < 2:
                        file_legacy += 1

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
                    cur_group: list[tuple] = []
                    for step in range(len(scs)):
                        ply = op + step
                        if step > 0:
                            prev_ply = ply - 1
                            if prev_ply % 2 == 0:
                                b_pts.append(idxs[prev_ply])
                            else:
                                w_pts.append(idxs[prev_ply])

                        if ply < min_ply or ply > max_ply:
                            continue
                        if ply >= late_ply and late_keep_prob < 1.0 and rng.random() > late_keep_prob:
                            continue

                        file_raw_plies += 1
                        stm_is_b = (ply % 2 == 0)
                        own = b_pts if stm_is_b else w_pts
                        opp = w_pts if stm_is_b else b_pts
                        key = d4_key(own, opp)
                        if key in seen or key in file_keys:
                            file_dedup += 1
                            continue
                        file_keys.add(key)

                        if w_game == "D":
                            out_wld = (0.0, 0.0, 1.0)
                        elif (w_game == "B" and stm_is_b) or (w_game == "W" and not stm_is_b):
                            out_wld = (1.0, 0.0, 0.0)
                        else:
                            out_wld = (0.0, 1.0, 0.0)

                        is_priority = 1 if ("cand" in matchup or "v4" in matchup or "v5" in matchup or (8 <= ply <= 48)) else 0
                        rec = (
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
                        file_items.append(rec)
                        cur_group.append(rec)
                    if cur_group:
                        file_groups.append(cur_group)
        except ValueError:
            raise
        except Exception as e:
            if not skip_corrupt_shards:
                raise RuntimeError(f"Failed reading input shard {fp}: {e}") from e
            print(f"WARN atomically discarding corrupt shard {fp}: {e}", flush=True)
            continue

        seen.update(file_keys)
        items.extend(file_items)
        game_groups.extend(file_groups)
        stats["total_games"] += file_games
        stats["rejected_games"] += file_rejected
        stats["legacy_games"] += file_legacy
        stats["dropped_draw_cap_games"] += file_dc_games
        stats["dropped_draw_cap_rows"] += file_dc_rows
        stats["raw_plies"] += file_raw_plies
        stats["dedup_skipped"] += file_dedup

    return items, game_groups, stats


def order_and_slice_items(
    items: list[tuple],
    game_groups: list[list[tuple]],
    gpu_ids: list[int],
    *,
    max_positions: int,
    group_by_game: bool,
    rng: random.Random,
) -> list[tuple[int, list[tuple]]]:
    """Order/subsample extracted items and assign slices to GPUs."""
    n_gpus = len(gpu_ids)
    if group_by_game:
        groups = list(game_groups)
        rng.shuffle(groups)
        selected_groups: list[list[tuple]] = []
        if max_positions > 0:
            rem = max_positions
            for grp in groups:
                if rem <= 0:
                    break
                if len(grp) <= rem:
                    selected_groups.append(grp)
                    rem -= len(grp)
                else:
                    selected_groups.append(grp[:rem])
                    rem = 0
        else:
            selected_groups = groups
        buckets: list[list[tuple]] = [[] for _ in range(n_gpus)]
        for grp in selected_groups:
            target = min(range(n_gpus), key=lambda i: len(buckets[i]))
            buckets[target].extend(grp)
        return [(gid, buckets[k]) for k, gid in enumerate(gpu_ids) if buckets[k]]

    ordered = list(items)
    if max_positions > 0 and len(ordered) > max_positions:
        pri = [x for x in ordered if x[8] == 1]
        oth = [x for x in ordered if x[8] == 0]
        rng.shuffle(pri)
        rng.shuffle(oth)
        ordered = pri[:max_positions] if len(pri) >= max_positions else (pri + oth[: max_positions - len(pri)])
        rng.shuffle(ordered)
    else:
        rng.shuffle(ordered)
    return [(gid, ordered[k::n_gpus]) for k, gid in enumerate(gpu_ids) if ordered[k::n_gpus]]


def _compute_relabel_plan_sha256(
    *,
    files: list[str],
    katago_sha256: str,
    model_sha256: str,
    args_dict: dict,
    active_slices: list[tuple[int, list[tuple]]],
) -> str:
    """Compute a deterministic SHA-256 fingerprint over inputs, params, binaries, and exact per-GPU item order."""
    items_hasher = hashlib.sha256()
    per_gpu_counts: dict[str, int] = {}
    for gid, sub in active_slices:
        per_gpu_counts[str(gid)] = len(sub)
        items_hasher.update(f"gpu:{gid}:{len(sub)};".encode("utf-8"))
        for it in sub:
            items_hasher.update(it[0])
            items_hasher.update(
                f"|{int(it[1])}|{it[2]}|{it[3]}|{it[4]}|{it[5]}|{it[6]}|{it[7][0]:.3f},{it[7][1]:.3f},{it[7][2]:.3f};".encode(
                    "utf-8"
                )
            )
    files_desc = []
    for fp in files:
        st = os.stat(fp)
        files_desc.append({"name": os.path.basename(fp), "size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)})
    payload = {
        "schema_version": 1,
        "katago_sha256": katago_sha256,
        "model_sha256": model_sha256,
        "files": files_desc,
        "params": {
            "shard_prefix": args_dict["shard_prefix"],
            "visits": args_dict["visits"],
            "pure_mcts_teacher": bool(args_dict.get("pure_mcts_teacher", False)),
            "group_by_game": bool(args_dict.get("group_by_game", False)),
            "drop_draw_cap": bool(args_dict.get("drop_draw_cap", False)),
            "min_ab_record_version": int(args_dict.get("min_ab_record_version", 1)),
            "shard_start": int(args_dict.get("shard_start", 0)),
            "shard_end": int(args_dict.get("shard_end", 0)),
            "max_positions": int(args_dict["max_positions"]),
            "min_ply": int(args_dict["min_ply"]),
            "max_ply": int(args_dict["max_ply"]),
            "late_ply": int(args_dict["late_ply"]),
            "late_keep_prob": float(args_dict["late_keep_prob"]),
            "ab_cp_temp": float(args_dict["ab_cp_temp"]),
            "raw_policy_weight": float(args_dict["raw_policy_weight"]),
            "raw_policy_max_top1": float(args_dict["raw_policy_max_top1"]),
            "policy_min_prob": float(args_dict["policy_min_prob"]),
            "policy_temp": float(args_dict["policy_temp"]),
            "policy_sum": int(args_dict["policy_sum"]),
            "shard_size": int(args_dict["shard_size"]),
            "nn_cache_power": int(args_dict.get("nn_cache_power", 21)),
            "seed": int(args_dict["seed"]),
            "gpu_ids": str(args_dict["gpu_ids"]),
        },
        "per_gpu_counts": per_gpu_counts,
        "items_sha256": items_hasher.hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def gpu_worker(gpu_id: int, items: list, args_dict: dict, ret_queue):
    n_total = len(items)
    if n_total == 0:
        raise ValueError(f"GPU {gpu_id} received 0 items to relabel; refusing silent empty success.")
    policy_sum = args_dict["policy_sum"]
    if not _is_strict_int(policy_sum) or policy_sum < 1 or policy_sum > 32767:
        raise ValueError(f"policy_sum must be an int in [1, 32767], got {policy_sum!r}")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    cfg_text = RELABEL_CFG.format(
        batch_size=args_dict["batch_size"],
        nn_cache_power=int(args_dict.get("nn_cache_power", 21)),
        analysis_threads=args_dict["analysis_threads"],
        nn_threads=args_dict["nn_threads"],
    )
    with tempfile.NamedTemporaryFile("w", suffix=f"_g{gpu_id}.cfg", delete=False) as tf:
        tf.write(cfg_text)
        cfg_path = tf.name

    t_gpu = time.time()
    shard_size = int(args_dict["shard_size"])
    if shard_size <= 0:
        raise ValueError(f"shard_size must be > 0, got {shard_size}")
    n_shards = (n_total + shard_size - 1) // shard_size
    written_rows = 0
    ab_cp_temp = float(args_dict["ab_cp_temp"])
    raw_pol_w = float(args_dict["raw_policy_weight"])
    raw_pol_max_top1 = float(args_dict["raw_policy_max_top1"])
    resp_timeout = float(args_dict.get("response_timeout", 120.0))
    prefix = args_dict["shard_prefix"]
    pure_mcts_teacher = bool(args_dict.get("pure_mcts_teacher", False))
    resume_shards = set(args_dict.get("resume_shards") or ())

    # Stage shards OUTSIDE output_dir (sibling dir + non-.npz .staged suffix) so recursive consumers
    # (e.g. Trainer os.walk) can NEVER discover unfinished shards!
    external_staging = args_dict.get("staging_dir")
    if external_staging:
        staging_dir = external_staging
        own_staging = False
    else:
        out_abs = os.path.abspath(args_dict["output_dir"])
        os.makedirs(out_abs, exist_ok=True)
        staging_dir = tempfile.mkdtemp(prefix=f".staging_relabel_g{gpu_id}_", dir=os.path.dirname(out_abs))
        own_staging = True
    staged_files: list[tuple[str, str]] = []
    wld_sum = np.zeros(3, dtype=np.float64)

    diag = {
        "requested_rows": n_total,
        "responded_rows": 0,
        "written_rows": 0,
        "resumed_shards": 0,
        "resumed_rows": 0,
        "rejected_rows": 0,
        "drawrate_missing_rows": 0,
        "draw_clamped_rows": 0,
        "abs_draw_corr_sum": 0.0,
        "exact_ab_fused_rows": 0,
        "legacy_or_bound_ab_rows": 0,
        "pure_mcts_teacher_rows": 0,
    }

    pending_shards: list[int] = []
    for shard_idx in range(n_shards):
        s = shard_idx * shard_size
        e = min(n_total, s + shard_size)
        m = e - s
        shard_name = f"{prefix}_g{gpu_id}_{shard_idx:04d}.npz"
        staged_path = os.path.join(staging_dir, shard_name + ".staged")
        if shard_idx in resume_shards:
            ok, n_res, sh_wld_sum = _validate_staged_shard(staged_path, m)
            if ok:
                staged_files.append((staged_path, os.path.join(args_dict["output_dir"], shard_name)))
                written_rows += n_res
                wld_sum += sh_wld_sum
                diag["resumed_shards"] += 1
                diag["resumed_rows"] += n_res
                diag["written_rows"] = written_rows
                print(
                    f"  [GPU {gpu_id}] Shard {shard_idx+1}/{n_shards}: RESUMED {n_res:,} rows from {shard_name}.staged",
                    flush=True,
                )
                continue
            try:
                if os.path.exists(staged_path):
                    os.remove(staged_path)
            except OSError:
                pass
        pending_shards.append(shard_idx)

    proc = None

    def _on_term(_signum, _frame):
        raise SystemExit(143)

    if threading.current_thread() is threading.main_thread():
        try:
            signal.signal(signal.SIGTERM, _on_term)
        except Exception:
            pass

    try:
        if pending_shards:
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
            reader_err: list[BaseException] = []

            def _reader(stream, q_out):
                try:
                    for ln in stream:
                        q_out.put(ln)
                except BaseException as exc:
                    reader_err.append(exc)
                finally:
                    q_out.put(None)

            rt = threading.Thread(target=_reader, args=(proc.stdout, resp_q), daemon=True)
            rt.start()

            newly_written = 0
            newly_staged_paths: list[str] = []
            for shard_idx in pending_shards:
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
                                "includePolicy": not pure_mcts_teacher,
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
                        if reader_err:
                            raise RuntimeError(f"GPU {gpu_id} stdout reader failed: {reader_err[0]}") from reader_err[0]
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

                    if pure_mcts_teacher:
                        ms = mcts_w + mcts_l + mcts_d
                        if not (math.isfinite(mcts_w) and math.isfinite(mcts_l) and math.isfinite(mcts_d)) or ms <= 0.0:
                            raise ValueError(f"Non-finite or zero pure MCTS WLD: {(mcts_w, mcts_l, mcts_d)}")
                        bw, bl, bd = mcts_w / ms, mcts_l / ms, mcts_d / ms
                        diag["pure_mcts_teacher_rows"] += 1
                    else:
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

                    if pure_mcts_teacher:
                        pol_vec = mcts_pol
                    else:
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

                shard_name = f"{prefix}_g{gpu_id}_{shard_idx:04d}.npz"
                staged_path = os.path.join(staging_dir, shard_name + ".staged")
                tmp_path = staged_path + ".tmp"
                with open(tmp_path, "wb") as tf:
                    np.savez_compressed(
                        tf,
                        binaryInputNCHWPacked=bin_arr,
                        globalInputNC=gi_arr,
                        globalTargetsNC=gt_arr,
                        policyTargetsNCMove=pt_arr,
                    )
                os.replace(tmp_path, staged_path)
                newly_staged_paths.append(staged_path)
                staged_files.append((staged_path, os.path.join(args_dict["output_dir"], shard_name)))
                written_rows += len(gt_arr)
                newly_written += len(gt_arr)
                wld_sum += gt_arr[:, 16:19].astype(np.float64).sum(axis=0)
                diag["written_rows"] = written_rows
                el = time.time() - t_gpu
                rate = newly_written / max(1e-6, el)
                rem_rows = max(0, n_total - written_rows)
                eta_m = rem_rows / max(1.0, rate) / 60.0
                print(
                    f"  [GPU {gpu_id}] Shard {shard_idx+1}/{n_shards}: {written_rows:,}/{n_total:,} "
                    f"({rate:.0f} pos/s, elapsed {el/60:.1f}m, ETA {eta_m:.1f}m) | "
                    f"td4 W/L/D={gt_arr[:,16].mean():.3f}/{gt_arr[:,17].mean():.3f}/{gt_arr[:,18].mean():.3f}",
                    flush=True,
                )

            proc.stdin.close()
            # Drain stdout completely to EOF and reject reader exceptions, trailing errors, or extra lines.
            # If KataGomo fails protocol/exit validation, invalidate shards written by THIS worker invocation
            # so a subsequent retry cannot silently resume unverified outputs.
            try:
                eof_deadline = time.monotonic() + min(resp_timeout, 60.0)
                while True:
                    rem = max(0.05, eof_deadline - time.monotonic())
                    try:
                        trailing = resp_q.get(timeout=rem)
                    except queue.Empty as exc:
                        raise TimeoutError(f"GPU {gpu_id} timed out waiting for KataGomo stdout EOF") from exc
                    if trailing is None:
                        if reader_err:
                            raise RuntimeError(f"GPU {gpu_id} stdout reader failed: {reader_err[0]}") from reader_err[0]
                        break
                    if trailing.strip():
                        raise RuntimeError(
                            f"GPU {gpu_id} received unexpected trailing KataGomo output after final response: "
                            f"{trailing.strip()[:200]!r}"
                        )

                rc = proc.wait(timeout=60)
                if rc != 0:
                    raise RuntimeError(f"GPU {gpu_id} KataGomo analysis exited with non-zero code {rc}")
            except Exception:
                for sp in newly_staged_paths:
                    try:
                        if os.path.exists(sp):
                            os.remove(sp)
                    except OSError:
                        pass
                raise

        # Publish locally staged shards ONLY after clean EOF and rc == 0 (with rollback on replace error)
        if own_staging:
            _publish_staged_batch_with_rollback(staged_files)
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
        if own_staging and os.path.isdir(staging_dir):
            shutil.rmtree(staging_dir, ignore_errors=True)

    diag["wld_sum"] = [float(wld_sum[0]), float(wld_sum[1]), float(wld_sum[2])]
    ret_queue.put((gpu_id, written_rows, n_shards, diag))


def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(description="Multi-GPU relabeler for Momoku AB .jsonl.gz shards -> .npz")
    ap.add_argument("--input-dirs", nargs="+", required=True, help="One or more dirs with Momoku AB .jsonl.gz shards")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--katago", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu-ids", default="0", help="Comma-separated unique GPU IDs (e.g. 0,1,2,3)")
    ap.add_argument("--shard-prefix", default="ab_relabel")
    ap.add_argument("--visits", type=int, default=128, help="KataGomo MCTS visits per position (default 128)")
    ap.add_argument(
        "--pure-mcts-teacher",
        action="store_true",
        default=False,
        help="Write pure MCTS WLD & visit policy (no AB value fusion, no raw policy blend/temp) for build_dataset pure_b24_npz",
    )
    ap.add_argument("--shard-start", type=int, default=0, help="Inclusive start index into sorted input .jsonl.gz shards")
    ap.add_argument("--shard-end", type=int, default=0, help="Exclusive end index into sorted input .jsonl.gz shards (0=all)")
    ap.add_argument("--drop-draw-cap", action="store_true", default=False, help="Drop AB games with end=='draw_cap'")
    ap.add_argument("--min-ab-record-version", type=int, default=1, help="Fail-closed minimum AB record version (2 blocks v1)")
    ap.add_argument(
        "--group-by-game",
        action="store_true",
        default=False,
        help="Shuffle at game granularity keeping consecutive plies adjacent for higher KataGomo nnCache/graph-search reuse",
    )
    ap.add_argument("--nn-cache-power", type=int, default=21, help="KataGomo nnCacheSizePowerOfTwo in [16, 25] (default 21)")
    ap.add_argument(
        "--checkpoint-dir",
        default="",
        help="Optional crash-safe shard staging & resume directory (MUST NOT overlap --output-dir)",
    )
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
    ap.add_argument("--exclude-jsonl", nargs="*", default=[])
    ap.add_argument("--overwrite", action="store_true", default=False, help="Replace existing same-prefix shards")
    ap.add_argument(
        "--skip-corrupt-shards",
        action="store_true",
        default=False,
        help="Atomically discard & skip corrupt input .jsonl.gz shards instead of failing",
    )
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args(argv)

    if not _is_strict_int(args.policy_sum) or args.policy_sum < 1 or args.policy_sum > 32767:
        raise ValueError(f"--policy-sum must be an int in [1, 32767], got {args.policy_sum!r}")
    if args.visits <= 0:
        raise ValueError(f"--visits must be > 0, got {args.visits}")
    if args.shard_size <= 0:
        raise ValueError(f"--shard-size must be > 0, got {args.shard_size}")
    if not (16 <= args.nn_cache_power <= 25):
        raise ValueError(f"--nn-cache-power must be in [16, 25], got {args.nn_cache_power}")
    if args.min_ab_record_version < 1:
        raise ValueError(f"--min-ab-record-version must be >= 1, got {args.min_ab_record_version}")
    if not (math.isfinite(args.ab_cp_temp) and args.ab_cp_temp > 0.0):
        raise ValueError(f"--ab-cp-temp must be finite and > 0, got {args.ab_cp_temp}")
    if not (math.isfinite(args.raw_policy_weight) and 0.0 <= args.raw_policy_weight <= 1.0):
        raise ValueError(f"--raw-policy-weight must be finite in [0, 1], got {args.raw_policy_weight}")
    if not (math.isfinite(args.policy_temp) and args.policy_temp > 0.0):
        raise ValueError(f"--policy-temp must be finite and > 0, got {args.policy_temp}")
    if not (math.isfinite(args.policy_min_prob) and 0.0 <= args.policy_min_prob < 1.0):
        raise ValueError(f"--policy-min-prob must be finite in [0, 1), got {args.policy_min_prob}")
    if args.pure_mcts_teacher:
        if args.raw_policy_weight != 0.0 or abs(args.policy_temp - 1.0) > 1e-9 or args.policy_min_prob != 0.0:
            raise ValueError(
                "--pure-mcts-teacher requires --raw-policy-weight 0.0, --policy-temp 1.0, and --policy-min-prob 0.0 "
                "(build_dataset.py owns downstream policy temperature and blending)."
            )

    if not os.path.isfile(args.katago):
        raise FileNotFoundError(f"KataGomo binary not found: {args.katago}")
    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"KataGomo model not found: {args.model}")

    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip() != ""]
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"--gpu-ids must be a non-empty list of unique GPU IDs, got {args.gpu_ids!r}")

    out_abs = os.path.abspath(args.output_dir)
    ckpt_dir = os.path.abspath(args.checkpoint_dir) if args.checkpoint_dir.strip() else ""
    if ckpt_dir:
        if _dirs_overlap(ckpt_dir, out_abs):
            raise ValueError(f"--checkpoint-dir ({ckpt_dir}) MUST NOT overlap --output-dir ({out_abs})")
        for in_d in args.input_dirs:
            if _dirs_overlap(ckpt_dir, os.path.abspath(in_d)):
                raise ValueError(f"--checkpoint-dir ({ckpt_dir}) MUST NOT overlap input dir ({in_d})")

    t0 = time.time()
    katago_sha256 = sha256_file(args.katago)
    model_sha256 = sha256_file(args.model)
    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    existing_prefix = sorted(glob.glob(os.path.join(args.output_dir, f"{args.shard_prefix}_g*_*.npz")))
    if existing_prefix and not args.overwrite:
        raise FileExistsError(
            f"Output dir {args.output_dir} already has {len(existing_prefix)} shard(s) matching "
            f"{args.shard_prefix}_g*_*.npz; pass --overwrite or use a fresh output directory."
        )

    excluded = load_excluded_keys(args.exclude_json) | load_excluded_jsonl_keys(args.exclude_jsonl)
    print(f"Loaded {len(excluded):,} excluded held-out D4 keys.", flush=True)

    files = select_input_shards(args.input_dirs, shard_start=args.shard_start, shard_end=args.shard_end)
    print(
        f"Scanning {len(files):,} AB game shards across {len(args.input_dirs)} dir(s) "
        f"(slice=[{args.shard_start}, {args.shard_end or 'end'}), drop_draw_cap={args.drop_draw_cap}, "
        f"min_v={args.min_ab_record_version})...",
        flush=True,
    )

    items, game_groups, scan_stats = extract_ab_items(
        files,
        excluded=excluded,
        min_ply=args.min_ply,
        max_ply=args.max_ply,
        late_ply=args.late_ply,
        late_keep_prob=args.late_keep_prob,
        drop_draw_cap=args.drop_draw_cap,
        min_ab_record_version=args.min_ab_record_version,
        skip_corrupt_shards=args.skip_corrupt_shards,
        rng=rng,
    )
    print(
        f"Extracted {len(items):,} unique AB positions from {scan_stats['total_games']:,} games "
        f"(legacy_unverified={scan_stats['legacy_games']:,}, rejected_malformed={scan_stats['rejected_games']:,}, "
        f"dropped_draw_cap_games={scan_stats['dropped_draw_cap_games']:,}, "
        f"raw_in_range={scan_stats['raw_plies']:,}, d4_dedup_skipped={scan_stats['dedup_skipped']:,}) "
        f"in {time.time()-t0:.1f}s.",
        flush=True,
    )
    if not items:
        raise RuntimeError("Extracted 0 unique AB positions to relabel; refusing silent empty success.")

    active_slices = order_and_slice_items(
        items,
        game_groups,
        gpu_ids,
        max_positions=args.max_positions,
        group_by_game=args.group_by_game,
        rng=rng,
    )
    del items, game_groups

    args_dict = dict(vars(args))
    plan_sha256 = _compute_relabel_plan_sha256(
        files=files,
        katago_sha256=katago_sha256,
        model_sha256=model_sha256,
        args_dict=args_dict,
        active_slices=active_slices,
    )

    resume_by_gpu: dict[int, set[int]] = {gid: set() for gid, _ in active_slices}
    plan_path = ""
    own_temp_staging = False
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        if os.stat(ckpt_dir).st_dev != os.stat(out_abs).st_dev:
            raise ValueError(
                f"--checkpoint-dir ({ckpt_dir}) and --output-dir ({out_abs}) must reside on the same "
                "filesystem so atomic os.replace publish cannot fail with EXDEV."
            )
        staging_dir = ckpt_dir
        plan_path = os.path.join(ckpt_dir, "plan.json")
        existing_staged = glob.glob(os.path.join(ckpt_dir, f"{args.shard_prefix}_g*_*.npz.staged"))
        if os.path.isfile(plan_path):
            with open(plan_path, "r", encoding="utf-8") as pf:
                prev_plan = json.load(pf)
            if prev_plan.get("plan_sha256") != plan_sha256:
                raise RuntimeError(
                    f"Checkpoint dir {ckpt_dir} plan_sha256 mismatch "
                    f"(existing={prev_plan.get('plan_sha256')!r} != current={plan_sha256!r}). "
                    "Use a fresh --checkpoint-dir or restore matching inputs/parameters."
                )
            for gid, sub in active_slices:
                n_sh = (len(sub) + args.shard_size - 1) // args.shard_size
                for s_idx in range(n_sh):
                    sp = os.path.join(ckpt_dir, f"{args.shard_prefix}_g{gid}_{s_idx:04d}.npz.staged")
                    if os.path.isfile(sp):
                        resume_by_gpu[gid].add(s_idx)
            print(
                f"Verified checkpoint plan {plan_sha256[:16]} in {ckpt_dir}: "
                f"{sum(len(v) for v in resume_by_gpu.values())} candidate staged shard(s) to resume.",
                flush=True,
            )
        elif existing_staged:
            raise RuntimeError(
                f"Checkpoint dir {ckpt_dir} contains {len(existing_staged)} staged shard(s) without plan.json; "
                "refusing unauthenticated resume."
            )
        else:
            plan_tmp = plan_path + ".tmp"
            with open(plan_tmp, "w", encoding="utf-8") as pf:
                json.dump(
                    {
                        "schema_version": 1,
                        "plan_sha256": plan_sha256,
                        "katago_sha256": katago_sha256,
                        "model_sha256": model_sha256,
                        "shard_prefix": args.shard_prefix,
                        "per_gpu_counts": {str(g): len(s) for g, s in active_slices},
                    },
                    pf,
                    indent=2,
                )
            os.replace(plan_tmp, plan_path)
        # Only after plan verification/creation, remove interrupted .tmp files owned by THIS job.
        owned_tmps = glob.glob(os.path.join(ckpt_dir, f"{args.shard_prefix}_g*_*.npz.staged.tmp"))
        for extra_tmp in ("plan.json.tmp", "relabel_manifest.json.staged.tmp"):
            cand = os.path.join(ckpt_dir, extra_tmp)
            if os.path.isfile(cand):
                owned_tmps.append(cand)
        for tmp_f in owned_tmps:
            try:
                os.remove(tmp_f)
            except OSError:
                pass
    else:
        staging_dir = tempfile.mkdtemp(prefix=f".staging_{args.shard_prefix}_", dir=os.path.dirname(out_abs))
        own_temp_staging = True

    args_dict["staging_dir"] = staging_dir
    print(
        f"Launching {len(active_slices)} GPU worker(s) {[g for g, _ in active_slices]} | visits={args.visits} | "
        f"pure_mcts_teacher={args.pure_mcts_teacher} | group_by_game={args.group_by_game} | "
        f"nn_cache_power={args.nn_cache_power} | T_cp={args.ab_cp_temp} | pol_sum={args.policy_sum}",
        flush=True,
    )

    t_run = time.time()
    ret_q = mp.Queue()
    procs = []
    publish_ok = False
    try:
        for gid, sub in active_slices:
            w_args = dict(args_dict)
            w_args["resume_shards"] = sorted(resume_by_gpu[gid])
            p = mp.Process(target=gpu_worker, args=(gid, sub, w_args, ret_q))
            p.start()
            procs.append(p)

        tot_rows = 0
        tot_shards = 0
        received = 0
        agg_diag: dict[str, float | int] = {}
        agg_wld_sum = np.zeros(3, dtype=np.float64)
        while received < len(active_slices):
            try:
                gid, r_cnt, s_cnt, w_diag = ret_q.get(timeout=2.0)
                tot_rows += r_cnt
                tot_shards += s_cnt
                received += 1
                for k, v in w_diag.items():
                    if k == "wld_sum":
                        agg_wld_sum += np.asarray(v, dtype=np.float64)
                    else:
                        agg_diag[k] = agg_diag.get(k, 0) + v
            except queue.Empty:
                for p in procs:
                    if not p.is_alive() and p.exitcode not in (0, None):
                        raise RuntimeError(f"GPU worker pid={p.pid} died with exit code {p.exitcode}")

        for p in procs:
            p.join(timeout=30)
            if p.exitcode != 0:
                raise RuntimeError(f"GPU worker exited with code {p.exitcode}")

        staged_shards = sorted(glob.glob(os.path.join(staging_dir, f"{args.shard_prefix}_g*_*.npz.staged")))
        if not staged_shards or tot_rows == 0 or len(staged_shards) != tot_shards:
            raise RuntimeError(
                f"Relabel workers produced {len(staged_shards)} staged shards (expected {tot_shards}) / "
                f"{tot_rows} rows; refusing to publish."
            )

        el = time.time() - t_run
        mean_wld = (agg_wld_sum / max(1, tot_rows)).tolist()
        shard_sha256s = {
            os.path.basename(src_p)[: -len(".staged")]: sha256_file(src_p) for src_p in staged_shards
        }
        manifest_payload = {
            "schema_version": 1,
            "status": "complete",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "plan_sha256": plan_sha256,
            "katago_sha256": katago_sha256,
            "model_sha256": model_sha256,
            "visits": int(args.visits),
            "pure_mcts_teacher": bool(args.pure_mcts_teacher),
            "group_by_game": bool(args.group_by_game),
            "drop_draw_cap": bool(args.drop_draw_cap),
            "min_ab_record_version": int(args.min_ab_record_version),
            "shard_start": int(args.shard_start),
            "shard_end": int(args.shard_end),
            "source_file_count": len(files),
            "min_ply": int(args.min_ply),
            "max_ply": int(args.max_ply),
            "late_ply": int(args.late_ply),
            "late_keep_prob": float(args.late_keep_prob),
            "policy_sum": int(args.policy_sum),
            "nn_cache_power": int(args.nn_cache_power),
            "seed": int(args.seed),
            "rows": int(tot_rows),
            "num_shards": int(tot_shards),
            "mean_wld": [round(float(x), 6) for x in mean_wld],
            "scan_stats": scan_stats,
            "diag": agg_diag,
            "shard_sha256s": shard_sha256s,
            "elapsed_s": round(el, 2),
        }
        manifest_staged = os.path.join(staging_dir, "relabel_manifest.json.staged")
        with open(manifest_staged + ".tmp", "w", encoding="utf-8") as mf:
            json.dump(manifest_payload, mf, indent=2)
        os.replace(manifest_staged + ".tmp", manifest_staged)

        staged_pairs = [
            (src_p, os.path.join(args.output_dir, os.path.basename(src_p)[: -len(".staged")]))
            for src_p in staged_shards
        ]
        staged_pairs.append((manifest_staged, os.path.join(args.output_dir, "relabel_manifest.json")))
        published = _publish_staged_batch_with_rollback(staged_pairs)
        publish_ok = True

        for old_f in existing_prefix:
            if os.path.realpath(old_f) not in published and os.path.exists(old_f):
                os.remove(old_f)
    except BaseException:
        for p in procs:
            if p.is_alive():
                p.terminate()
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.kill()
                p.join(timeout=5)
        raise
    finally:
        if own_temp_staging:
            if os.path.isdir(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
        elif publish_ok and ckpt_dir:
            # Never recursively delete a user-supplied checkpoint_dir; remove only our own plan.json and rmdir if empty.
            if plan_path and os.path.isfile(plan_path):
                try:
                    os.remove(plan_path)
                except OSError:
                    pass
            try:
                os.rmdir(ckpt_dir)
            except OSError:
                pass

    print(
        f"RELABEL_ALL_DONE: wrote {tot_rows:,} rows across {tot_shards} shards to {args.output_dir} "
        f"in {el/60:.1f} min ({tot_rows/max(1e-6, el):.0f} pos/s aggregate) | "
        f"mean_wld={[round(x, 4) for x in mean_wld]} | diag={json.dumps(agg_diag)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
