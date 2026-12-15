#!/usr/bin/env python3
"""Offline data cleaning pipeline for KataGomo 15x15 Freestyle .npz datasets.

Outputs standard KataGomo-schema .npz shards directly consumable by
`pytorch-nnue-trainer` (`dataset_type: batched_katago_numpy`).

Hardened v8 cleaning stages:
  1. Strict valid-row filter: targetWeight > 0, hasPolicyTarget0 > 0, finite WLD within
     simplex tolerance (`tol=1e-5`, `sum_tol=1e-3`, clipped & renormalized to `[0, 1]`)
     for BOTH TD0 (`0:3`) and TD4 (`16:19`), full 225-bit board mask (plane 0 all 1s),
     non-negative finite policy, no stone overlap (`own & opp == 0`), positive legal mass.
  2. Unified occupied-cell masking & zero-mass rejection on EVERY row (both
     singletons and duplicate groups — never backfills argmax onto index 0).
  3. D4 canonical board deduplication with exact canonical-board byte check
     (protects against uint64 hash collisions) and correct `inv_perms[s]` ->
     `perms[rep_sym]` policy frame alignment.
  4. Stabilizer orbit averaging for symmetric boards (`|H_x| > 1`).
  5. Exact largest-remainder integer quantization to `--policy-sum` (default 30000)
     with strict post-quantization invariants (`q.sum() == policy_sum`, `q[occ].sum() == 0`,
     `q.min() >= 0`).
  6. Mandatory `--source-stage` guard preventing accidental double-blending of already-fused
     AB or KD shards, input/output directory overlap rejection, and atomic shard emission.
"""

import argparse
import glob
import json
import math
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


def valid_board_mask(bin_arr: np.ndarray) -> np.ndarray:
    """Return boolean mask for (N, 3, 29) uint8 boards whose plane 0 has all 225 on-board bits set.

    Matches `pytorch-nnue-trainer`'s `dataset/raw_npz.py` requirement (`np.all(planes[:, 0])`).
    """
    if bin_arr.dtype != np.uint8 or bin_arr.ndim != 3 or bin_arr.shape[1:] != (3, 29):
        raise ValueError(
            f"Expected uint8 (N, 3, 29) binaryInputNCHWPacked, got dtype={bin_arr.dtype}, shape={bin_arr.shape}"
        )
    return (bin_arr[:, 0, :28] == 0xFF).all(axis=1) & ((bin_arr[:, 0, 28] & 0x80) == 0x80)


def validate_npz_shard_schema(
    bn: np.ndarray,
    gi: np.ndarray,
    gt: np.ndarray,
    pt: np.ndarray,
    label: str,
) -> None:
    """Validate mandatory KataGomo 15x15 NPZ shard shapes, dtypes, and aligned row counts.

    Matches `pytorch-nnue-trainer` native schema requirements:
      - `binaryInputNCHWPacked`: uint8 (N, >=3, 29)
      - `globalInputNC`: 2D with width == 1 or >= 6 (contains STM column)
      - `globalTargetsNC`: floating-point 2D with >= 27 cols (prevents int WLD truncation)
      - `policyTargetsNCMove`: 3D (N, >=1, 226)
    """
    if bn.dtype != np.uint8 or bn.ndim != 3 or bn.shape[1] < 3 or bn.shape[2] != 29:
        raise ValueError(f"Shard {label}: bad binaryInputNCHWPacked dtype={bn.dtype}, shape={bn.shape}")
    if gi.ndim != 2 or not (gi.shape[1] == 1 or gi.shape[1] >= 6):
        raise ValueError(
            f"Shard {label}: bad globalInputNC shape={gi.shape}, expected (N, 1) or (N, >=6) for STM"
        )
    if not np.issubdtype(gt.dtype, np.floating):
        raise TypeError(
            f"Shard {label}: globalTargetsNC must have floating dtype for continuous WLD, got {gt.dtype}"
        )
    if gt.ndim != 2 or gt.shape[1] < 27:
        raise ValueError(f"Shard {label}: bad globalTargetsNC shape={gt.shape}, expected >=27 cols")
    if pt.ndim != 3 or pt.shape[1] < 1 or pt.shape[2] != 226:
        raise ValueError(f"Shard {label}: bad policyTargetsNCMove shape={pt.shape}, expected (N, >=1, 226)")
    n = len(bn)
    if not (len(gi) == n and len(gt) == n and len(pt) == n):
        raise ValueError(
            f"Shard {label}: row count mismatch bn={len(bn)}, gi={len(gi)}, gt={len(gt)}, pt={len(pt)}"
        )


def valid_wld_mask(x: np.ndarray, tol: float = 1e-5, sum_tol: float = 1e-3) -> np.ndarray:
    """Return boolean mask for (N, 3) WLD rows within float tolerance `tol` of the probability simplex."""
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) WLD array, got shape {x.shape}")
    return (
        np.isfinite(x).all(axis=1)
        & (x >= -tol).all(axis=1)
        & (x <= 1.0 + tol).all(axis=1)
        & (np.abs(x.sum(axis=1) - 1.0) <= sum_tol)
    )


def clip_and_renorm_wld(x: np.ndarray) -> np.ndarray:
    """Clip tiny floating-point tolerance overshoot on validated WLD rows and renormalize."""
    out = np.clip(x.astype(np.float64, copy=True), 0.0, 1.0)
    s = out.sum(axis=1, keepdims=True)
    np.divide(out, s, out=out, where=s > 0.0)
    return out.astype(np.float32)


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
        frac = np.where(legal_pos, scaled - floored, -1.0)
        order = np.argsort(-frac, kind="mergesort")
        for idx in order[:rem]:
            if not legal_pos[idx]:
                break
            floored[idx] += 1
    elif rem < 0:
        frac = np.where((~occ) & (floored > 0), scaled - floored, 2.0)
        order = np.argsort(frac, kind="mergesort")
        for idx in order[:-rem]:
            if floored[idx] > 0:
                floored[idx] -= 1

    q = floored.astype(np.int16)
    if int(q.sum()) != target_sum or int(q[occ].sum()) != 0 or int(q.min()) < 0:
        return np.zeros(225, dtype=np.int16), False
    return q, True


def d4_canonical_key_and_sym_from_packed(bin_arr: np.ndarray, chunk_size: int = 200000):
    """Return (stones_u16, canonical_u64_hash, winning_sym_idx) from packed (N, 3, 29) uint8."""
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
      - Verifies exact canonical board bytes inside every multi-member hash bucket.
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
        clean_pol, ok = sanitize_policy_row(pol, occ_r)
        if not ok:
            pt_f[rep] = 0.0
            keep_mask[rep] = False
            return False
        if stabilizer_avg:
            clean_pol = stabilizer_average_policy(own_r, opp_r, clean_pol, perms)
            clean_pol, ok = sanitize_policy_row(clean_pol, occ_r)
            if not ok:
                pt_f[rep] = 0.0
                keep_mask[rep] = False
                return False
        pt_f[rep] = clean_pol
        keep_mask[rep] = True
        return True

    # Vectorized fast path for singleton groups: batch-check occupied masking & non-trivial stabilizer
    single_groups = np.flatnonzero(group_counts == 1)
    if len(single_groups) > 0:
        single_reps = order[group_starts[single_groups]]
        chunk = 100000
        for cs in range(0, len(single_reps), chunk):
            ce = min(len(single_reps), cs + chunk)
            idxs = single_reps[cs:ce]
            unp = np.unpackbits(bin_arr[idxs, 1:3, :], axis=2, count=225, bitorder="big")
            own_b = unp[:, 0, :]
            opp_b = unp[:, 1, :]
            occ_b = (own_b | opp_b).astype(bool)

            pol_b = pt_f[idxs].astype(np.float64, copy=True)
            row_ok = np.isfinite(pol_b).all(axis=1) & (pol_b.min(axis=1) >= 0.0)
            pol_b[occ_b] = 0.0
            ms = pol_b.sum(axis=1)
            row_ok &= np.isfinite(ms) & (ms > 0.0)
            pol_b = np.divide(pol_b, ms[:, None], out=np.zeros_like(pol_b), where=(ms[:, None] > 0.0))

            if stabilizer_avg:
                # Only rows with at least one non-identity stabilizer need orbit averaging
                has_stab = np.zeros(len(idxs), dtype=bool)
                for s in range(1, 8):
                    p = perms[s]
                    eq_s = np.all(own_b[:, p] == own_b, axis=1) & np.all(opp_b[:, p] == opp_b, axis=1)
                    has_stab |= eq_s
                sym_rows = np.flatnonzero(row_ok & has_stab)
                for ri in sym_rows:
                    pol_b[ri] = stabilizer_average_policy(own_b[ri], opp_b[ri], pol_b[ri].astype(np.float32), perms)
                    pol_b[ri, occ_b[ri]] = 0.0
                    s_r = float(pol_b[ri].sum())
                    if s_r > 0.0:
                        pol_b[ri] /= s_r
                    else:
                        row_ok[ri] = False

            pt_f[idxs] = np.where(row_ok[:, None], pol_b, 0.0).astype(np.float32)
            keep_mask[idxs] = row_ok

    multi_groups = np.flatnonzero(group_counts > 1)
    for g in multi_groups:
        st = int(group_starts[g])
        cnt = int(group_counts[g])
        members = order[st : st + cnt]

        subgroups: dict[bytes, list[int]] = {}
        for m in members:
            mi = int(m)
            key_b = canonical_board_bytes(bin_arr[mi], int(syms[mi]), inv_perms)
            subgroups.setdefault(key_b, []).append(mi)

        for sub_members in subgroups.values():
            if len(sub_members) == 1:
                _finalize_rep(sub_members[0], pt_f[sub_members[0]])
                continue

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
    """Prune low-visit noise tail, apply optional temperature scaling, and quantize to int16."""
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
        finite_row = np.isfinite(blk).all(axis=1) & (blk.min(axis=1) >= 0.0)
        blk[occ_blk] = 0.0
        bs = blk.sum(axis=1, keepdims=True)
        row_ok = finite_row & (bs[:, 0] > 0.0)
        blk = np.divide(blk, bs, out=np.zeros_like(blk), where=bs > 0.0)

        if min_prob > 0.0:
            # Preserve ALL cells tied at top-1 probability (protects symmetric orbits)
            masked_for_top1 = np.where(occ_blk, -1.0, blk)
            max_p = masked_for_top1.max(axis=1, keepdims=True)
            keep = (~occ_blk) & ((blk >= min_prob) | ((max_p > 0.0) & (blk >= max_p - 1e-12)))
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


def _check_no_dir_overlap(input_dirs: list[str], output_dir: str):
    out_real = os.path.realpath(output_dir)
    for d in input_dirs:
        in_real = os.path.realpath(d)
        try:
            common = os.path.commonpath([in_real, out_real])
        except ValueError:
            continue
        if common in (in_real, out_real):
            raise ValueError(
                f"Input path {d!r} and output directory {output_dir!r} overlap. "
                f"Always write cleaned shards to a separate directory."
            )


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
        required=True,
        help="Explicit input target stage (required to prevent accidental double-blending of AB/KD shards)",
    )
    ap.add_argument("--allow-reblend", action="store_true", default=False, help="Explicitly override double-blend guard")
    ap.add_argument("--value-alpha-mcts", type=float, default=0.85,
                    help="Blend weight on td_level=4 MCTS root value vs td_level=0 outcome (written to cols 16..18)")
    ap.add_argument("--recursive", action="store_true", default=True, help="Search input dirs recursively for .npz")
    ap.add_argument("--exclude-files", nargs="*", default=[], help="Basenames or paths of .npz files to exclude")
    ap.add_argument("--overwrite", action="store_true", default=False, help="Allow overwriting existing clean_*.npz shards")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # Validate CLI parameter ranges
    alpha = float(args.value_alpha_mcts)
    if not (math.isfinite(alpha) and 0.0 <= alpha <= 1.0):
        raise ValueError(f"--value-alpha-mcts must be finite in [0, 1], got {alpha}")
    if not (math.isfinite(args.policy_temp) and args.policy_temp > 0.0):
        raise ValueError(f"--policy-temp must be finite and > 0, got {args.policy_temp}")
    if not (math.isfinite(args.policy_min_prob) and 0.0 <= args.policy_min_prob < 1.0):
        raise ValueError(f"--policy-min-prob must be finite in [0, 1), got {args.policy_min_prob}")
    if not (math.isfinite(args.late_keep_prob) and 0.0 <= args.late_keep_prob <= 1.0):
        raise ValueError(f"--late-keep-prob must be finite in [0, 1], got {args.late_keep_prob}")
    if not (math.isfinite(args.max_draw_frac) and 0.0 < args.max_draw_frac <= 1.0):
        raise ValueError(f"--max-draw-frac must be finite in (0, 1], got {args.max_draw_frac}")
    if args.shard_size <= 0:
        raise ValueError(f"--shard-size must be > 0, got {args.shard_size}")
    if args.policy_sum < 1 or args.policy_sum > 32767:
        raise ValueError(f"--policy-sum must be in [1, 32767], got {args.policy_sum}")

    if args.source_stage != "raw_mcts" and abs(alpha - 1.0) > 1e-6 and not args.allow_reblend:
        raise ValueError(
            f"Refusing to re-blend value targets (alpha={alpha}) on --source-stage={args.source_stage}. "
            f"Pass --value-alpha-mcts 1.0 or --allow-reblend if intentional."
        )

    _check_no_dir_overlap(args.input_dirs, args.output_dir)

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

    perms, inv_perms = _build_d4_tables()

    bin_list, gi_list, gt_list, pt_list = [], [], [], []
    raw_total = 0
    dropped_invalid = 0
    dropped_bad_wld = 0
    dropped_bad_mask = 0

    for f in files:
        with np.load(f, allow_pickle=False) as d:
            gt = d["globalTargetsNC"]
            pt = d["policyTargetsNCMove"]
            gi = d["globalInputNC"]
            bn_full = d["binaryInputNCHWPacked"]
            validate_npz_shard_schema(bn_full, gi, gt, pt, f)
            bn = bn_full[:, :3, :]
            ok_mask = valid_board_mask(bn)
            no_overlap = (bn[:, 1, :] & bn[:, 2, :]).sum(axis=1) == 0
            ok_td0 = valid_wld_mask(gt[:, 0:3])
            ok_td4 = valid_wld_mask(gt[:, 16:19])
            ok_wld = ok_td0 & ok_td4
            p_raw = pt[:, 0, :225]
            nonneg_p = np.isfinite(p_raw).all(axis=1) & (p_raw >= 0).all(axis=1)
            valid = (
                (gt[:, 25] > 0.0)
                & (gt[:, 26] > 0.0)
                & ok_mask
                & no_overlap
                & ok_wld
                & nonneg_p
                & (p_raw.sum(axis=1) > 0)
            )
            raw_total += len(gt)
            dropped_bad_mask += int((~ok_mask).sum())
            dropped_bad_wld += int((~ok_wld).sum())
            dropped_invalid += int((~valid).sum())
            if not np.any(valid):
                continue
            gt_v = gt[valid].astype(np.float32, copy=True)
            gt_v[:, 0:3] = clip_and_renorm_wld(gt_v[:, 0:3])
            gt_v[:, 16:19] = clip_and_renorm_wld(gt_v[:, 16:19])
            bin_list.append(bn[valid].copy())
            gi_list.append(gi[valid].copy())
            gt_list.append(gt_v)
            pt_list.append(pt[valid, :1, :226].copy())

    if not bin_list:
        raise RuntimeError(
            f"No valid rows survived initial filtering across {len(files)} file(s) "
            f"(raw={raw_total:,}, bad_mask={dropped_bad_mask:,}, bad_wld={dropped_bad_wld:,})"
        )

    bin_arr = np.concatenate(bin_list, axis=0)
    gi_arr = np.concatenate(gi_list, axis=0)
    gt_arr = np.concatenate(gt_list, axis=0)
    pt_arr = np.concatenate(pt_list, axis=0)
    del bin_list, gi_list, gt_list, pt_list

    n0 = len(gt_arr)
    print(
        f"Loaded {len(files)} files: raw={raw_total:,}, dropped_invalid={dropped_invalid:,} "
        f"(bad_mask={dropped_bad_mask:,}, bad_wld={dropped_bad_wld:,}), valid={n0:,} ({time.time()-t0:.1f}s)"
    )

    t_h = time.time()
    stones, hashes, syms = d4_canonical_key_and_sym_from_packed(bin_arr)
    print(f"Computed stone counts & D4 hashes for {n0:,} rows in {time.time()-t_h:.1f}s")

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
        bin_arr, gi_arr, gt_arr, pt_f, stones, hashes, syms = (
            bin_arr[pre_valid], gi_arr[pre_valid], gt_arr[pre_valid], pt_f[pre_valid],
            stones[pre_valid], hashes[pre_valid], syms[pre_valid],
        )
        print(f"Dropped {n_bad_pol:,} rows with zero legal policy mass after occupied-cell masking.")

    if len(gt_arr) == 0:
        raise RuntimeError("No valid rows left after occupied-cell policy masking.")

    # Step 1: Blend value target (alpha * td4 MCTS + (1-alpha) * td0 outcome)
    if abs(alpha - 1.0) > 1e-6:
        vt_blend = alpha * gt_arr[:, 16:19].astype(np.float64) + (1.0 - alpha) * gt_arr[:, 0:3].astype(np.float64)
        gt_arr[:, 16:19] = clip_and_renorm_wld(vt_blend)
        del vt_blend

    # Step 2: D4 canonical dedup + target averaging + stabilizer orbit averaging
    if args.dedup:
        t1 = time.time()
        n_before = len(gt_arr)
        keep_mask, n_multi, n_dups = merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, perms, inv_perms, stabilizer_avg=args.stabilizer_avg
        )
        del hashes
        bin_arr, gi_arr, gt_arr, pt_f, stones = (
            bin_arr[keep_mask], gi_arr[keep_mask], gt_arr[keep_mask], pt_f[keep_mask], stones[keep_mask]
        )
        # Re-validate WLD after group averaging
        wld_ok = valid_wld_mask(gt_arr[:, 0:3]) & valid_wld_mask(gt_arr[:, 16:19])
        if not np.all(wld_ok):
            bin_arr, gi_arr, gt_arr, pt_f, stones = (
                bin_arr[wld_ok], gi_arr[wld_ok], gt_arr[wld_ok], pt_f[wld_ok], stones[wld_ok]
            )
        gt_arr[:, 0:3] = clip_and_renorm_wld(gt_arr[:, 0:3])
        gt_arr[:, 16:19] = clip_and_renorm_wld(gt_arr[:, 16:19])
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
        bin_arr, gi_arr, gt_arr, q_pol = bin_arr[q_valid], gi_arr[q_valid], gt_arr[q_valid], q_pol[q_valid]
        print(f"Dropped {n_qdrop:,} rows that failed post-quantization policy invariants.")

    n_final = len(gt_arr)
    if n_final == 0:
        raise RuntimeError("No valid rows remained after policy quantization.")

    # Step 6: Global shuffle & atomic per-shard emission (avoids allocating full 10.9 GiB pt_out!)
    perm = rng.permutation(n_final)
    n_shards = (n_final + args.shard_size - 1) // args.shard_size
    written_paths = set()
    for i in range(n_shards):
        idx = perm[i * args.shard_size : min(n_final, (i + 1) * args.shard_size)]
        pt_shard = np.zeros((len(idx), 2, 226), dtype=np.int16)
        pt_shard[:, 0, :225] = q_pol[idx]
        out_path = os.path.join(args.output_dir, f"clean_{i:04d}.npz")
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "wb") as tf:
            np.savez_compressed(
                tf,
                binaryInputNCHWPacked=bin_arr[idx],
                globalInputNC=gi_arr[idx],
                globalTargetsNC=gt_arr[idx],
                policyTargetsNCMove=pt_shard,
            )
        os.replace(tmp_path, out_path)
        written_paths.add(os.path.realpath(out_path))

    # Remove any stale extra clean_*.npz shards ONLY after all new shards succeeded
    for old_f in existing:
        if os.path.realpath(old_f) not in written_paths and os.path.exists(old_f):
            os.remove(old_f)

    manifest = {
        "source_stage": args.source_stage,
        "output_stage": "already_blended" if abs(alpha - 1.0) > 1e-6 else args.source_stage,
        "value_alpha_mcts": alpha,
        "policy_min_prob": args.policy_min_prob,
        "policy_temp": args.policy_temp,
        "policy_sum": args.policy_sum,
        "raw_rows": raw_total,
        "final_rows": n_final,
        "n_shards": n_shards,
        "mean_wld_td4": [
            round(float(gt_arr[:, 16].mean()), 6),
            round(float(gt_arr[:, 17].mean()), 6),
            round(float(gt_arr[:, 18].mean()), 6),
        ],
    }
    with open(os.path.join(args.output_dir, "clean_manifest.json"), "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)

    print(
        f"Done! Wrote {n_shards} shards ({n_final:,} rows, pol_sum={args.policy_sum}) to {args.output_dir} in {time.time()-t0:.1f}s.\n"
        f"Final target stats (td4 blend alpha={alpha}): W={gt_arr[:,16].mean():.3f}, L={gt_arr[:,17].mean():.3f}, D={gt_arr[:,18].mean():.3f}"
    )


if __name__ == "__main__":
    main()
