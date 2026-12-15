#!/usr/bin/env python3
"""Offline data cleaning pipeline for KataGomo 15x15 Freestyle .npz datasets.

Outputs standard KataGomo-schema .npz shards directly consumable by
`pytorch-nnue-trainer` (`dataset_type: batched_katago_numpy`).

Cleaning stages:
  1. Valid-row filter (targetWeight > 0, hasPolicyTarget0 > 0, non-empty policy).
  2. D4 canonical board deduplication: merges exact symmetry-equivalent positions
     (rotating/flipping policy targets into the canonical representative's frame
     and averaging soft value + policy targets across duplicates!).
  3. Excess-draw rebalancing: keeps 100% of decisive positions and downsamples
     excess drawn positions so draw share <= `--max-draw-frac`.
  4. Dead late-game garbage subsampling: downsamples `stones >= --late-ply-thresh`
     trivial positions (`|W-L| > 0.99`) to `--late-keep-prob`.
  5. Policy target cleaning: prunes Dirichlet/low-visit noise tail (`< --policy-min-prob`,
     always preserving top-1) and applies optional temperature sharpening (`--policy-temp`).
  6. Value target blending: writes `alpha * MCTS_root(td4) + (1-alpha) * outcome(td0)`
     into `globalTargetsNC[:, 16:19]` (used via `value_td_level: 4` in trainer).
  7. Global shuffle and 50,000-row shard emission.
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
):
    """Merge D4-equivalent board positions by canonicalizing policy targets into each group's
    representative frame and averaging both soft values and policies.

    Note on permutation direction:
      `d4_canonical_key_and_sym_from_packed` computes `<x, R_s w> = <R_s^{-1} x, w>`, where
      `perms[s]` applies `R_s`. Thus mapping board/policy `x` to the canonical frame requires
      `inv_perms[s]`, and mapping canonical back to representative `rep` requires `perms[rep_sym]`.
    """
    n0 = len(hashes)
    order = np.argsort(hashes, kind="mergesort")
    h_sorted = hashes[order]
    is_new = np.empty(n0, dtype=bool)
    is_new[0] = True
    is_new[1:] = h_sorted[1:] != h_sorted[:-1]
    group_starts = np.flatnonzero(is_new)
    group_counts = np.diff(np.append(group_starts, n0))
    rep_idx = order[group_starts]
    multi_groups = np.flatnonzero(group_counts > 1)

    if len(multi_groups) > 0:
        for g in multi_groups:
            st = group_starts[g]
            cnt = group_counts[g]
            members = order[st : st + cnt]
            rep = members[0]
            rep_sym = int(syms[rep])
            gt_arr[rep, 16:19] = gt_arr[members, 16:19].mean(axis=0)
            gt_arr[rep, 0:3] = gt_arr[members, 0:3].mean(axis=0)

            acc_canon = np.zeros(225, dtype=np.float32)
            for m in members:
                acc_canon += pt_f[m][inv_perms[int(syms[m])]]
            acc_canon /= float(cnt)
            merged_pol = acc_canon[perms[rep_sym]]

            # Guarantee zero policy mass on occupied squares of `rep` (also protects symmetric stabilizers).
            rep_occ = np.unpackbits(
                bin_arr[rep, 1, :] | bin_arr[rep, 2, :], bitorder="big"
            )[:225].astype(bool)
            merged_pol[rep_occ] = 0.0
            s_pol = float(merged_pol.sum())
            if s_pol > 0.0:
                merged_pol /= s_pol
            pt_f[rep] = merged_pol

    keep_mask = np.zeros(n0, dtype=bool)
    keep_mask[rep_idx] = True
    return keep_mask, len(multi_groups), n0 - len(group_starts)


def clean_policy_batch(pt_float: np.ndarray, min_prob: float, temp: float, chunk_size: int = 200000) -> np.ndarray:
    """Prune low-visit noise tail and apply optional temperature scaling, return int16 (sum~10000)."""
    n = len(pt_float)
    out = np.empty((n, 225), dtype=np.int16)
    for s in range(0, n, chunk_size):
        e = min(n, s + chunk_size)
        blk = pt_float[s:e].copy()
        if min_prob > 0.0:
            top1_idx = np.argmax(blk, axis=1)
            keep = blk >= min_prob
            keep[np.arange(len(blk)), top1_idx] = True
            blk = np.where(keep, blk, 0.0)
            bs = blk.sum(axis=1, keepdims=True)
            blk = np.divide(blk, bs, out=np.zeros_like(blk), where=bs > 0)

        if abs(temp - 1.0) > 1e-4:
            inv_t = 1.0 / temp
            blk = np.where(blk > 0.0, np.power(np.maximum(blk, 1e-12), inv_t), 0.0)
            bs = blk.sum(axis=1, keepdims=True)
            blk = np.divide(blk, bs, out=np.zeros_like(blk), where=bs > 0)

        q = np.rint(blk * 10000.0).astype(np.int16)
        zero_rows = q.sum(axis=1) <= 0
        if np.any(zero_rows):
            top1 = np.argmax(blk[zero_rows], axis=1)
            q[zero_rows, top1] = 10000
        out[s:e] = q
    return out


def main():
    ap = argparse.ArgumentParser(description="Clean and deduplicate KataGomo 15x15 .npz datasets")
    ap.add_argument("--input-dirs", nargs="+", required=True, help="Input directories containing raw .npz")
    ap.add_argument("--output-dir", required=True, help="Output directory for cleaned .npz shards")
    ap.add_argument("--shard-size", type=int, default=50000, help="Rows per output shard")
    ap.add_argument("--dedup", action="store_true", default=True, help="Enable D4 canonical dedup + target averaging")
    ap.add_argument("--no-dedup", action="store_false", dest="dedup")
    ap.add_argument("--max-draw-frac", type=float, default=0.35, help="Target max fraction of drawn rows (1.0=no cap)")
    ap.add_argument("--late-ply-thresh", type=int, default=100, help="Stone count threshold for dead endgame subsampling")
    ap.add_argument("--late-keep-prob", type=float, default=0.20, help="Keep prob for trivial late-game rows")
    ap.add_argument("--policy-min-prob", type=float, default=0.005, help="Prune policy tail below this prob")
    ap.add_argument("--policy-temp", type=float, default=1.0, help="Policy temperature scaling (<1 sharpens)")
    ap.add_argument("--value-alpha-mcts", type=float, default=0.85,
                    help="Blend weight on td_level=4 MCTS root value vs td_level=0 outcome (written to cols 16..18)")
    ap.add_argument("--recursive", action="store_true", default=True, help="Search input dirs recursively for .npz")
    ap.add_argument("--exclude-files", nargs="*", default=[], help="Basenames or paths of .npz files to exclude")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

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

    perms, inv_perms = _build_d4_tables()

    # Load all shards (compact arrays: ~300 bytes/row -> 2.3M rows ~ 0.7 GB RAM)
    # Note: we only keep the 4 keys needed by `batched_katago_numpy` (`binaryInputNCHWPacked`,
    # `globalInputNC`, `globalTargetsNC`, `policyTargetsNCMove`), cutting disk/RAM by ~40%!
    bin_list, gi_list, gt_list, pt_list = [], [], [], []
    raw_total = 0
    dropped_invalid = 0

    for f in files:
        with np.load(f, allow_pickle=False) as d:
            gt = d["globalTargetsNC"]
            pt = d["policyTargetsNCMove"]
            # Valid row check: targetWeight > 0, hasPolicy0 > 0, policy sum > 0
            valid = (gt[:, 25] > 0.0) & (gt[:, 26] > 0.0) & (pt[:, 0, :225].sum(axis=1) > 0)
            raw_total += len(gt)
            dropped_invalid += int((~valid).sum())
            if not np.any(valid):
                continue
            bin_list.append(d["binaryInputNCHWPacked"][valid, :3, :].copy())
            gi_list.append(d["globalInputNC"][valid].copy())
            gt_list.append(gt[valid].copy())
            pt_list.append(pt[valid, :1, :226].copy())

    bin_arr = np.concatenate(bin_list, axis=0)
    gi_arr = np.concatenate(gi_list, axis=0)
    gt_arr = np.concatenate(gt_list, axis=0)
    pt_arr = np.concatenate(pt_list, axis=0)
    del bin_list, gi_list, gt_list, pt_list

    n0 = len(gt_arr)
    print(f"Loaded {len(files)} files: raw={raw_total:,}, dropped_invalid={dropped_invalid:,}, valid={n0:,} ({time.time()-t0:.1f}s)")

    # Compute stones + D4 canonical hashes in bounded-RAM chunks
    t_h = time.time()
    stones, hashes, syms = d4_canonical_key_and_sym_from_packed(bin_arr)
    print(f"Computed stone counts & D4 hashes for {n0:,} rows in {time.time()-t_h:.1f}s")

    # Normalize policy to float32 probability in-place per chunk (avoids holding pt_arr + pt_f simultaneously)
    pt_f = np.empty((n0, 225), dtype=np.float32)
    for s in range(0, n0, 200000):
        e = min(n0, s + 200000)
        blk = pt_arr[s:e, 0, :225].astype(np.float32)
        bs = blk.sum(axis=1, keepdims=True)
        np.divide(blk, bs, out=blk, where=bs > 0)
        pt_f[s:e] = blk
    del pt_arr

    # Step 1: Blend value target (alpha * td4 MCTS + (1-alpha) * td0 outcome)
    alpha = float(args.value_alpha_mcts)
    vt_blend = alpha * gt_arr[:, 16:19] + (1.0 - alpha) * gt_arr[:, 0:3]
    vt_blend_sum = vt_blend.sum(axis=1, keepdims=True)
    vt_blend = np.divide(vt_blend, vt_blend_sum, out=vt_blend, where=vt_blend_sum > 0)
    gt_arr[:, 16:19] = vt_blend
    del vt_blend, vt_blend_sum

    # Step 2: D4 canonical dedup + target averaging (canonicalizes duplicate policies into rep's frame!)
    if args.dedup:
        t1 = time.time()
        keep_mask, n_multi, n_dups = merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, perms, inv_perms
        )
        del hashes
        bin_arr = bin_arr[keep_mask]
        gi_arr = gi_arr[keep_mask]
        gt_arr = gt_arr[keep_mask]
        pt_f = pt_f[keep_mask]
        stones = stones[keep_mask]
        print(f"D4 Dedup: {n0:,} -> {len(gt_arr):,} unique (merged {n_dups:,} dups across {n_multi:,} groups in {time.time()-t1:.1f}s)")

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

    # Step 5: Policy tail pruning & optional temperature sharpening
    n_final = len(gt_arr)
    pt_out = np.zeros((n_final, 2, 226), dtype=np.int16)
    pt_out[:, 0, :225] = clean_policy_batch(pt_f, args.policy_min_prob, args.policy_temp)
    del pt_f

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
        f"Done! Wrote {n_shards} shards ({n_final:,} rows) to {args.output_dir} in {time.time()-t0:.1f}s.\n"
        f"Final target stats (td4 blend alpha={alpha}): W={gt_arr[:,16].mean():.3f}, L={gt_arr[:,17].mean():.3f}, D={gt_arr[:,18].mean():.3f}"
    )


if __name__ == "__main__":
    main()
