#!/usr/bin/env python3
"""Offline data cleaning pipeline for KataGomo 15x15 Freestyle .npz datasets.

Outputs standard KataGomo-schema .npz shards directly consumable by
`pytorch-nnue-trainer` (`dataset_type: batched_katago_numpy`).

Hardened v8 cleaning stages:
  1. Valid-row filter: targetWeight > 0, hasPolicyTarget0 > 0, finite non-negative
     targets, no stone overlap (`own & opp == 0`), positive legal policy mass.
  2. Unified occupied-cell masking & zero-mass rejection on EVERY row (both
     singletons and duplicate groups — never backfills argmax onto index 0).
  3. D4 canonical board deduplication with exact canonical-board byte check
     (protects against uint64 hash collisions) and correct `inv_perms[s]` ->
     `perms[rep_sym]` policy frame alignment.
  4. Stabilizer orbit averaging for symmetric boards (`|H_x| > 1`) so hard-D4
     networks receive symmetry-consistent policy targets.
  5. Excess-draw rebalancing and optional dead late-game subsampling.
  6. Policy tail pruning, temperature scaling, and exact largest-remainder
     integer quantization to `--policy-sum` (default 30000) with strict post-
     quantization invariants (`q.sum() == policy_sum`, `q[occ].sum() == 0`,
     `q.min() >= 0`).
  7. Value target blending guarded by `--source-stage` to prevent accidental
     double-blending of already-fused AB or KD shards.
"""

import argparse
import glob
import os
import time
import numpy as np


def _build_d4_tables():
    """Precompute 8 D4 index permutations for 15x15 boards (225 cells)."""
    idx = np.arange(225, dtype=np.int32).reshape(15, 15)
    perms = []
    inv_perms = []
    for k in range(4):
        r = np.rot90(idx, k)
        for mat in (r, np.fliplr(r)):
            p = mat.reshape(-1)
            perms.append(p)
            inv = np.empty_like(p)
            inv[p] = np.arange(225, dtype=np.int32)
            inv_perms.append(inv)
    return perms, inv_perms


def unpack_own_opp(bin_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack a single (3, 29) packed board row into (225,) uint8 own/opp arrays."""
    unpacked = np.unpackbits(bin_row[1:3], axis=1, count=225, bitorder="big")
    return unpacked[0], unpacked[1]


def canonical_board_bytes(
    bin_row: np.ndarray, sym_idx: int, inv_perms: list[np.ndarray]
) -> bytes:
    """Return exact canonical (own, opp) bytes for a single packed row under `inv_perms[sym_idx]`."""
    own, opp = unpack_own_opp(bin_row)
    inv_p = inv_perms[sym_idx]
    return own[inv_p].tobytes() + opp[inv_p].tobytes()


def stabilizer_average_policy(
    own_flat: np.ndarray,
    opp_flat: np.ndarray,
    pol_flat: np.ndarray,
    perms: list[np.ndarray],
) -> np.ndarray:
    """Average policy over the board's exact D4 stabilizer subgroup H_x = {g in D4 : g(x) == x}."""
    stab = [0]
    for s in range(1, 8):
        p = perms[s]
        if np.array_equal(own_flat[p], own_flat) and np.array_equal(opp_flat[p], opp_flat):
            stab.append(s)
    if len(stab) == 1:
        return pol_flat
    acc = np.zeros(225, dtype=np.float64)
    for s in stab:
        acc += pol_flat[perms[s]]
    acc /= float(len(stab))
    return acc.astype(np.float32)


def sanitize_policy_row(
    pol: np.ndarray, occ: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Validate finite non-negative policy, zero occupied cells, renormalize.

    Returns (normalized_float32_policy, is_valid). Never backfills argmax on all-zero rows.
    """
    if pol.shape != (225,) or not np.isfinite(pol).all():
        return np.zeros(225, dtype=np.float32), False
    if float(pol.min()) < 0.0:
        return np.zeros(225, dtype=np.float32), False
    clean = pol.astype(np.float64, copy=True)
    clean[occ] = 0.0
    mass = float(clean.sum())
    if not np.isfinite(mass) or mass <= 0.0:
        return np.zeros(225, dtype=np.float32), False
    clean /= mass
    return clean.astype(np.float32), True


def quantize_policy_largest_remainder(
    probs: np.ndarray, occ: np.ndarray, target_sum: int = 30000
) -> tuple[np.ndarray, bool]:
    """Quantize a normalized probability vector to exact int16 sum == `target_sum`.

    Guarantees:
      - `q[occ].sum() == 0`
      - `q.min() >= 0`
      - `int(q.sum()) == target_sum`
    Returns `(zeros, False)` if legal mass is non-positive or non-finite.
    """
    if target_sum <= 0 or target_sum > 32767:
        raise ValueError(f"target_sum must be in [1, 32767] for int16, got {target_sum}")
    p, ok = sanitize_policy_row(probs, occ)
    if not ok:
        return np.zeros(225, dtype=np.int16), False
    legal_pos = (~occ) & (p > 0.0)
    if not np.any(legal_pos):
        return np.zeros(225, dtype=np.int16), False

    scaled = p.astype(np.float64) * float(target_sum)
    floored = np.floor(scaled).astype(np.int32)
    floored[occ] = 0
    rem = int(target_sum - int(floored.sum()))
    if rem > 0:
        frac = scaled - floored
        # Only distribute remainders onto legal cells (preferring positive-prob cells).
        frac = np.where(legal_pos, frac, -1.0)
        order = np.argsort(-frac, kind="mergesort")
        for idx in order[:rem]:
            if not legal_pos[idx]:
                break
            floored[idx] += 1
    elif rem < 0:
        # Defensive clamp in case of floating-point overshoot.
        frac = scaled - floored
        pos_cells = np.where((~occ) & (floored > 0), frac, 2.0)
        order = np.argsort(pos_cells, kind="mergesort")
        for idx in order[:-rem]:
            if floored[idx] > 0:
                floored[idx] -= 1

    q = floored.astype(np.int16)
    if int(q.sum()) != target_sum or int(q[occ].sum()) != 0 or int(q.min()) < 0:
        return np.zeros(225, dtype=np.int16), False
    return q, True


def d4_canonical_key_and_sym_from_packed(bin_arr: np.ndarray, chunk_size: int = 200000):
    """Return (stones_u16, canonical_u64_hash, winning_sym_idx) from packed (N, 3, 29) uint8.

    Processed in chunks so peak RAM stays <1 GB even on 10M-30M rows.
    """
    n = bin_arr.shape[0]
    rng = np.random.default_rng(0x5EED123456789ABC)
    w_own = rng.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)
    w_opp = rng.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)

    sym_weights = []
    for k in range(4):
        ro = np.rot90(w_own, k)
        rp = np.rot90(w_opp, k)
        for wo_m, wp_m in ((ro, rp), (np.fliplr(ro), np.fliplr(rp))):
            sym_weights.append((wo_m.reshape(-1).copy(), wp_m.reshape(-1).copy()))

    stones = np.empty(n, dtype=np.uint16)
    best_h = np.empty(n, dtype=np.uint64)
    best_sym = np.empty(n, dtype=np.uint8)

    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        unpacked = np.unpackbits(bin_arr[s:e], axis=2, count=225, bitorder="big")
        own = unpacked[:, 1, :]
        opp = unpacked[:, 2, :]
        stones[s:e] = own.sum(axis=1, dtype=np.uint16) + opp.sum(axis=1, dtype=np.uint16)

        own_u = own.astype(np.uint64)
        opp_u = opp.astype(np.uint64)
        ch_h = np.full(e - s, np.uint64((1 << 64) - 1), dtype=np.uint64)
        ch_sym = np.zeros(e - s, dtype=np.uint8)

        for sym_idx, (wo_flat, wp_flat) in enumerate(sym_weights):
            h = (own_u @ wo_flat) ^ ((opp_u @ wp_flat) * np.uint64(0x9E3779B97F4A7C15))
            better = h < ch_h
            ch_h = np.where(better, h, ch_h)
            ch_sym = np.where(better, np.uint8(sym_idx), ch_sym)

        best_h[s:e] = ch_h
        best_sym[s:e] = ch_sym

    return stones, best_h, best_sym


def merge_d4_duplicate_groups(
    bin_arr: np.ndarray,
    gt_arr: np.ndarray,
    pt_f: np.ndarray,
    hashes: np.ndarray,
    syms: np.ndarray,
    perms: list[np.ndarray],
    inv_perms: list[np.ndarray],
    stabilizer_avg: bool = True,
):
    """Merge D4-equivalent board positions by canonicalizing policy targets into each group's
    representative frame and averaging both soft values and policies.

    Hardened invariants:
      - Verifies exact canonical board bytes inside every multi-member hash bucket so a uint64
        hash collision never merges distinct boards.
      - Masks occupied squares and rejects all-zero/invalid policies on BOTH singletons and
        merged groups (never silently passes illegal policy mass through).
      - Applies stabilizer orbit averaging (`H_x`) on symmetric boards when `stabilizer_avg=True`.
    """
    n0 = len(hashes)
    if n0 == 0:
        return np.zeros(0, dtype=bool), 0, 0

    order = np.argsort(hashes, kind="mergesort")
    h_sorted = hashes[order]
    is_new = np.empty(n0, dtype=bool)
    is_new[0] = True
    is_new[1:] = h_sorted[1:] != h_sorted[:-1]
    group_starts = np.flatnonzero(is_new)
    group_counts = np.diff(np.append(group_starts, n0))

    keep_mask = np.zeros(n0, dtype=bool)
    n_multi = 0
    n_dups = 0

    def _finalize_rep(rep: int, pol: np.ndarray):
        own_r, opp_r = unpack_own_opp(bin_arr[rep])
        occ_r = (own_r | opp_r).astype(bool)
        if stabilizer_avg:
            pol = stabilizer_average_policy(own_r, opp_r, pol, perms)
        clean_pol, ok = sanitize_policy_row(pol, occ_r)
        if not ok:
            pt_f[rep] = 0.0
            keep_mask[rep] = False
            return False
        pt_f[rep] = clean_pol
        keep_mask[rep] = True
        return True

    for g in range(len(group_starts)):
        st = int(group_starts[g])
        cnt = int(group_counts[g])
        members = order[st : st + cnt]

        if cnt == 1:
            rep = int(members[0])
            _finalize_rep(rep, pt_f[rep])
            continue

        # Exact canonical board byte verification (guards against uint64 hash collisions)
        subgroups: dict[bytes, list[int]] = {}
        for m in members:
            mi = int(m)
            key_b = canonical_board_bytes(bin_arr[mi], int(syms[mi]), inv_perms)
            subgroups.setdefault(key_b, []).append(mi)

        for sub_members in subgroups.values():
            if len(sub_members) == 1:
                _finalize_rep(sub_members[0], pt_f[sub_members[0]])
                continue

            # Filter to members with valid legal policy mass before averaging
            valid_members = []
            acc_canon = np.zeros(225, dtype=np.float64)
            for mi in sub_members:
                own_m, opp_m = unpack_own_opp(bin_arr[mi])
                occ_m = (own_m | opp_m).astype(bool)
                clean_m, ok_m = sanitize_policy_row(pt_f[mi], occ_m)
                if not ok_m:
                    continue
                valid_members.append(mi)
                acc_canon += clean_m[inv_perms[int(syms[mi])]]

            if not valid_members:
                continue

            rep = valid_members[0]
            rep_sym = int(syms[rep])
            gt_arr[rep, 16:19] = gt_arr[valid_members, 16:19].mean(axis=0)
            gt_arr[rep, 0:3] = gt_arr[valid_members, 0:3].mean(axis=0)

            acc_canon /= float(len(valid_members))
            merged_pol = acc_canon[perms[rep_sym]].astype(np.float32)
            if _finalize_rep(rep, merged_pol):
                n_multi += 1
                n_dups += len(sub_members) - 1

    return keep_mask, n_multi, n_dups


def clean_policy_batch(
    pt_float: np.ndarray,
    bin_arr: np.ndarray,
    min_prob: float,
    temp: float,
    policy_sum: int = 30000,
    chunk_size: int = 200000,
) -> tuple[np.ndarray, np.ndarray]:
    """Prune low-visit noise tail, apply optional temperature scaling, and quantize to int16.

    Returns `(q_int16, valid_mask)`. Rows with zero legal mass or non-finite values are
    flagged `valid_mask[i] = False` instead of writing `argmax` onto index 0.
    """
    n = len(pt_float)
    out = np.zeros((n, 225), dtype=np.int16)
    valid = np.zeros(n, dtype=bool)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        blk = pt_float[s:e].astype(np.float64, copy=True)
        occ_blk = (
            np.unpackbits(bin_arr[s:e, 1, :] | bin_arr[s:e, 2, :], axis=1, count=225, bitorder="big")
            .astype(bool)
        )
        # Strict pre-mask & finite check
        finite_row = np.isfinite(blk).all(axis=1) & (blk.min(axis=1) >= 0.0)
        blk[occ_blk] = 0.0
        bs = blk.sum(axis=1, keepdims=True)
        row_ok = finite_row & (bs[:, 0] > 0.0)
        blk = np.divide(blk, bs, out=np.zeros_like(blk), where=bs > 0.0)

        if min_prob > 0.0:
            # Find top-1 strictly over legal cells
            masked_for_top1 = np.where(occ_blk, -1.0, blk)
            top1_idx = np.argmax(masked_for_top1, axis=1)
            keep = (~occ_blk) & (blk >= min_prob)
            keep[np.arange(len(blk)), top1_idx] = row_ok
            blk = np.where(keep, blk, 0.0)
            bs = blk.sum(axis=1, keepdims=True)
            row_ok &= bs[:, 0] > 0.0
            blk = np.divide(blk, bs, out=np.zeros_like(blk), where=bs > 0.0)

        if abs(temp - 1.0) > 1e-4:
            inv_t = 1.0 / temp
            blk = np.where((~occ_blk) & (blk > 0.0), np.power(np.maximum(blk, 1e-12), inv_t), 0.0)
            bs = blk.sum(axis=1, keepdims=True)
            row_ok &= bs[:, 0] > 0.0
            blk = np.divide(blk, bs, out=np.zeros_like(blk), where=bs > 0.0)

        for i in range(e - s):
            if not row_ok[i]:
                continue
            q_i, ok_i = quantize_policy_largest_remainder(blk[i], occ_blk[i], target_sum=policy_sum)
            if ok_i:
                out[s + i] = q_i
                valid[s + i] = True
    return out, valid


def main():
    ap = argparse.ArgumentParser(description="Clean and deduplicate KataGomo 15x15 .npz datasets")
    ap.add_argument("--input-dirs", nargs="+", required=True, help="Input directories containing raw .npz")
    ap.add_argument("--output-dir", required=True, help="Output directory for cleaned .npz shards")
    ap.add_argument("--shard-size", type=int, default=50000, help="Rows per output shard")
    ap.add_argument("--dedup", action="store_true", default=True, help="Enable D4 canonical dedup + target averaging")
    ap.add_argument("--no-dedup", action="store_false", dest="dedup")
    ap.add_argument("--stabilizer-avg", action="store_true", default=True, help="Average symmetric-board policy over stabilizer H_x")
    ap.add_argument("--no-stabilizer-avg", action="store_false", dest="stabilizer_avg")
    ap.add_argument("--max-draw-frac", type=float, default=0.35, help="Target max fraction of drawn rows (1.0=no cap)")
    ap.add_argument("--late-ply-thresh", type=int, default=100, help="Stone count threshold for dead endgame subsampling")
    ap.add_argument("--late-keep-prob", type=float, default=0.20, help="Keep prob for trivial late-game rows")
    ap.add_argument("--policy-min-prob", type=float, default=0.0, help="Prune policy tail below this prob (v8 default: 0.0)")
    ap.add_argument("--policy-temp", type=float, default=1.0, help="Policy temperature scaling (<1 sharpens)")
    ap.add_argument("--policy-sum", type=int, default=30000, help="Target integer sum for quantized policy (default 30000)")
    ap.add_argument(
        "--source-stage",
        choices=["raw_mcts", "already_blended", "kd_blended"],
        default="raw_mcts",
        help="Input target stage; guards against accidental double-blending already fused AB/KD shards",
    )
    ap.add_argument("--allow-reblend", action="store_true", default=False, help="Explicitly override double-blend guard")
    ap.add_argument("--value-alpha-mcts", type=float, default=0.85,
                    help="Blend weight on td_level=4 MCTS root value vs td_level=0 outcome (written to cols 16..18)")
    ap.add_argument("--recursive", action="store_true", default=True, help="Search input dirs recursively for .npz")
    ap.add_argument("--exclude-files", nargs="*", default=[], help="Basenames or paths of .npz files to exclude")
    ap.add_argument("--overwrite", action="store_true", default=False, help="Allow overwriting existing clean_*.npz shards")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    alpha = float(args.value_alpha_mcts)
    if args.source_stage != "raw_mcts" and abs(alpha - 1.0) > 1e-6 and not args.allow_reblend:
        raise ValueError(
            f"Refusing to re-blend value targets (alpha={alpha}) on --source-stage={args.source_stage}. "
            f"Pass --value-alpha-mcts 1.0 or --allow-reblend if intentional."
        )

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    excl = set(args.exclude_files)
    excl_base = set(os.path.basename(x) for x in args.exclude_files)
    files = []
    for d in args.input_dirs:
        if os.path.isfile(d):
            found = [d]
        elif args.recursive:
            found = sorted(glob.glob(os.path.join(d, "**", "*.npz"), recursive=True))
        else:
            found = sorted(glob.glob(os.path.join(d, "*.npz")))
        for f in found:
            if f in excl or os.path.basename(f) in excl_base:
                continue
            files.append(f)
    assert files, f"No .npz files found in {args.input_dirs}"
    os.makedirs(args.output_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(args.output_dir, "clean_*.npz")))
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output directory {args.output_dir} already contains {len(existing)} clean_*.npz shard(s). "
            f"Pass --overwrite or use a fresh directory to prevent stale shard mixing."
        )
    for old_f in existing:
        os.remove(old_f)

    perms, inv_perms = _build_d4_tables()

    bin_list, gi_list, gt_list, pt_list = [], [], [], []
    raw_total = 0
    dropped_invalid = 0

    for f in files:
        with np.load(f, allow_pickle=False) as d:
            gt = d["globalTargetsNC"]
            pt = d["policyTargetsNCMove"]
            bn = d["binaryInputNCHWPacked"][:, :3, :]
            # Strict validity: targetWeight > 0, hasPolicy0 > 0, finite values, non-negative policy, no stone overlap
            no_overlap = (bn[:, 1, :] & bn[:, 2, :]).sum(axis=1) == 0
            finite_gt = np.isfinite(gt[:, 0:3]).all(axis=1) & np.isfinite(gt[:, 16:19]).all(axis=1)
            p_raw = pt[:, 0, :225]
            nonneg_p = (p_raw >= 0).all(axis=1)
            valid = (gt[:, 25] > 0.0) & (gt[:, 26] > 0.0) & no_overlap & finite_gt & nonneg_p & (p_raw.sum(axis=1) > 0)
            raw_total += len(gt)
            dropped_invalid += int((~valid).sum())
            if not np.any(valid):
                continue
            bin_list.append(bn[valid].copy())
            gi_list.append(d["globalInputNC"][valid].copy())
            gt_list.append(gt[valid].copy())
            pt_list.append(pt[valid, :1, :226].copy())

    if not bin_list:
        raise RuntimeError(f"No valid rows survived initial filtering across {len(files)} file(s) (raw={raw_total:,})")

    bin_arr = np.concatenate(bin_list, axis=0)
    gi_arr = np.concatenate(gi_list, axis=0)
    gt_arr = np.concatenate(gt_list, axis=0)
    pt_arr = np.concatenate(pt_list, axis=0)
    del bin_list, gi_list, gt_list, pt_list

    n0 = len(gt_arr)
    print(f"Loaded {len(files)} files: raw={raw_total:,}, dropped_invalid={dropped_invalid:,}, valid={n0:,} ({time.time()-t0:.1f}s)")

    t_h = time.time()
    stones, hashes, syms = d4_canonical_key_and_sym_from_packed(bin_arr)
    print(f"Computed stone counts & D4 hashes for {n0:,} rows in {time.time()-t_h:.1f}s")

    # Normalize policy to float32 probability in-place per chunk (with occupied-cell masking!)
    pt_f = np.empty((n0, 225), dtype=np.float32)
    pre_valid = np.ones(n0, dtype=bool)
    for s in range(0, n0, 200000):
        e = min(n0, s + 200000)
        blk = pt_arr[s:e, 0, :225].astype(np.float32)
        occ_blk = (
            np.unpackbits(bin_arr[s:e, 1, :] | bin_arr[s:e, 2, :], axis=1, count=225, bitorder="big")
            .astype(bool)
        )
        blk[occ_blk] = 0.0
        bs = blk.sum(axis=1, keepdims=True)
        pre_valid[s:e] = np.isfinite(blk).all(axis=1) & (blk.min(axis=1) >= 0.0) & (bs[:, 0] > 0.0)
        np.divide(blk, bs, out=blk, where=bs > 0)
        pt_f[s:e] = blk
    del pt_arr

    if not np.all(pre_valid):
        n_bad_pol = int((~pre_valid).sum())
        bin_arr = bin_arr[pre_valid]
        gi_arr = gi_arr[pre_valid]
        gt_arr = gt_arr[pre_valid]
        pt_f = pt_f[pre_valid]
        stones = stones[pre_valid]
        hashes = hashes[pre_valid]
        syms = syms[pre_valid]
        print(f"Dropped {n_bad_pol:,} rows with zero legal policy mass after occupied-cell masking.")

    if len(gt_arr) == 0:
        raise RuntimeError("No valid rows left after occupied-cell policy masking.")

    # Step 1: Blend value target (alpha * td4 MCTS + (1-alpha) * td0 outcome)
    if abs(alpha - 1.0) > 1e-6:
        vt_blend = alpha * gt_arr[:, 16:19] + (1.0 - alpha) * gt_arr[:, 0:3]
        vt_blend_sum = vt_blend.sum(axis=1, keepdims=True)
        vt_blend = np.divide(vt_blend, vt_blend_sum, out=vt_blend, where=vt_blend_sum > 0)
        gt_arr[:, 16:19] = vt_blend
        del vt_blend, vt_blend_sum

    # Step 2: D4 canonical dedup + target averaging + stabilizer orbit averaging
    if args.dedup:
        t1 = time.time()
        n_before = len(gt_arr)
        keep_mask, n_multi, n_dups = merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, perms, inv_perms, stabilizer_avg=args.stabilizer_avg
        )
        del hashes
        bin_arr = bin_arr[keep_mask]
        gi_arr = gi_arr[keep_mask]
        gt_arr = gt_arr[keep_mask]
        pt_f = pt_f[keep_mask]
        stones = stones[keep_mask]
        print(f"D4 Dedup: {n_before:,} -> {len(gt_arr):,} unique (merged {n_dups:,} dups across {n_multi:,} groups in {time.time()-t1:.1f}s)")
    elif args.stabilizer_avg:
        keep_s = np.ones(len(gt_arr), dtype=bool)
        for i in range(len(gt_arr)):
            own_i, opp_i = unpack_own_opp(bin_arr[i])
            occ_i = (own_i | opp_i).astype(bool)
            pol_i = stabilizer_average_policy(own_i, opp_i, pt_f[i], perms)
            clean_i, ok_i = sanitize_policy_row(pol_i, occ_i)
            pt_f[i] = clean_i
            keep_s[i] = ok_i
        if not np.all(keep_s):
            bin_arr, gi_arr, gt_arr, pt_f, stones = (
                bin_arr[keep_s], gi_arr[keep_s], gt_arr[keep_s], pt_f[keep_s], stones[keep_s]
            )

    # Step 3: Dead late-game garbage subsampling
    n_cur = len(gt_arr)
    is_dead_late = (stones >= args.late_ply_thresh) & (np.abs(gt_arr[:, 0] - gt_arr[:, 1]) > 0.99)
    if args.late_keep_prob < 1.0 and np.any(is_dead_late):
        keep_late = (~is_dead_late) | (rng.random(n_cur) < args.late_keep_prob)
        dropped_late = int((~keep_late).sum())
        bin_arr, gi_arr, gt_arr, pt_f, stones = (
            bin_arr[keep_late], gi_arr[keep_late], gt_arr[keep_late], pt_f[keep_late], stones[keep_late]
        )
        print(f"Late-game garbage filter (stones>={args.late_ply_thresh}, keep={args.late_keep_prob}): dropped {dropped_late:,}, left {len(gt_arr):,}")

    # Step 4: Excess draw rebalancing
    n_cur = len(gt_arr)
    is_draw = gt_arr[:, 2] > 0.5
    n_draw = int(is_draw.sum())
    n_decisive = n_cur - n_draw
    if args.max_draw_frac < 1.0 and n_draw > 0 and n_decisive > 0:
        cur_draw_frac = n_draw / float(n_cur)
        if cur_draw_frac > args.max_draw_frac:
            target_draws = int(round(n_decisive * args.max_draw_frac / (1.0 - args.max_draw_frac)))
            draw_keep_prob = min(1.0, target_draws / float(n_draw))
            keep_draw = (~is_draw) | (rng.random(n_cur) < draw_keep_prob)
            dropped_draws = int((~keep_draw).sum())
            bin_arr, gi_arr, gt_arr, pt_f, stones = (
                bin_arr[keep_draw], gi_arr[keep_draw], gt_arr[keep_draw], pt_f[keep_draw], stones[keep_draw]
            )
            print(
                f"Draw rebalance ({100*cur_draw_frac:.1f}% -> {100*gt_arr[:,2].mean():.1f}%): "
                f"dropped {dropped_draws:,} draws, left {len(gt_arr):,}"
            )

    # Step 5: Policy tail pruning, temperature scaling, & exact largest-remainder quantization
    q_pol, q_valid = clean_policy_batch(
        pt_f, bin_arr, args.policy_min_prob, args.policy_temp, policy_sum=args.policy_sum
    )
    del pt_f
    if not np.all(q_valid):
        n_qdrop = int((~q_valid).sum())
        bin_arr = bin_arr[q_valid]
        gi_arr = gi_arr[q_valid]
        gt_arr = gt_arr[q_valid]
        q_pol = q_pol[q_valid]
        print(f"Dropped {n_qdrop:,} rows that failed post-quantization policy invariants.")

    n_final = len(gt_arr)
    if n_final == 0:
        raise RuntimeError("No valid rows remained after policy quantization.")

    pt_out = np.zeros((n_final, 2, 226), dtype=np.int16)
    pt_out[:, 0, :225] = q_pol
    del q_pol

    # Step 6: Global shuffle & write 50k-row shards via index slicing (avoids doubling RAM!)
    perm = rng.permutation(n_final)
    n_shards = (n_final + args.shard_size - 1) // args.shard_size
    for i in range(n_shards):
        idx = perm[i * args.shard_size : min(n_final, (i + 1) * args.shard_size)]
        out_path = os.path.join(args.output_dir, f"clean_{i:04d}.npz")
        np.savez_compressed(
            out_path,
            binaryInputNCHWPacked=bin_arr[idx],
            globalInputNC=gi_arr[idx],
            globalTargetsNC=gt_arr[idx],
            policyTargetsNCMove=pt_out[idx],
        )

    print(
        f"Done! Wrote {n_shards} shards ({n_final:,} rows, pol_sum={args.policy_sum}) to {args.output_dir} in {time.time()-t0:.1f}s.\n"
        f"Final target stats (td4 blend alpha={alpha}): W={gt_arr[:,16].mean():.3f}, L={gt_arr[:,17].mean():.3f}, D={gt_arr[:,18].mean():.3f}"
    )


if __name__ == "__main__":
    main()
