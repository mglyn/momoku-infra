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


def d4_canonical_key_and_sym(own: np.ndarray, opp: np.ndarray):
    """Return (canonical_u64_hash, winning_sym_idx) for each board in (N, 225) uint8."""
    n = own.shape[0]
    rng = np.random.default_rng(0x5EED123456789ABC)
    w_own = rng.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)
    w_opp = rng.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)

    own_u = own.astype(np.uint64)
    opp_u = opp.astype(np.uint64)

    best_h = np.full(n, np.uint64((1 << 64) - 1), dtype=np.uint64)
    best_sym = np.zeros(n, dtype=np.uint8)

    sym_idx = 0
    for k in range(4):
        ro = np.rot90(w_own, k)
        rp = np.rot90(w_opp, k)
        for wo_m, wp_m in ((ro, rp), (np.fliplr(ro), np.fliplr(rp))):
            h = (own_u @ wo_m.reshape(-1)) ^ ((opp_u @ wp_m.reshape(-1)) * np.uint64(0x9E3779B97F4A7C15))
            better = h < best_h
            best_h = np.where(better, h, best_h)
            best_sym = np.where(better, np.uint8(sym_idx), best_sym)
            sym_idx += 1

    return best_h, best_sym


def clean_policy_batch(pt_float: np.ndarray, min_prob: float, temp: float) -> np.ndarray:
    """Prune low-visit noise tail and apply optional temperature scaling, return int16 (sum~10000)."""
    # pt_float: (N, 225) normalized probability distribution
    if min_prob > 0.0:
        top1_idx = np.argmax(pt_float, axis=1)
        keep = pt_float >= min_prob
        keep[np.arange(len(pt_float)), top1_idx] = True
        pt_float = np.where(keep, pt_float, 0.0)
        s = pt_float.sum(axis=1, keepdims=True)
        pt_float = np.divide(pt_float, s, out=np.zeros_like(pt_float), where=s > 0)

    if abs(temp - 1.0) > 1e-4:
        # p' ~ p^(1/temp) on positive support
        inv_t = 1.0 / temp
        pt_float = np.where(pt_float > 0.0, np.power(np.maximum(pt_float, 1e-12), inv_t), 0.0)
        s = pt_float.sum(axis=1, keepdims=True)
        pt_float = np.divide(pt_float, s, out=np.zeros_like(pt_float), where=s > 0)

    # Quantize to int16 with scale 10000 (preserving >=1 on top1)
    q = np.rint(pt_float * 10000.0).astype(np.int16)
    zero_rows = q.sum(axis=1) <= 0
    if np.any(zero_rows):
        top1 = np.argmax(pt_float[zero_rows], axis=1)
        q[zero_rows, top1] = 10000
    return q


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
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    files = []
    for d in args.input_dirs:
        files.extend(sorted(glob.glob(os.path.join(d, "*.npz"))))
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

    # Unpack own/opp stones for filtering & canonical dedup
    unpacked = np.unpackbits(bin_arr, axis=2, count=225, bitorder="big")
    own = unpacked[:, 1, :]
    opp = unpacked[:, 2, :]
    stones = (own + opp).sum(axis=1)

    # Normalize policy to float32 probability for merging/cleaning
    pt_f = pt_arr[:, 0, :225].astype(np.float32)
    pt_sum = pt_f.sum(axis=1, keepdims=True)
    pt_f = np.divide(pt_f, pt_sum, out=np.zeros_like(pt_f), where=pt_sum > 0)

    # Step 1: Blend value target (alpha * td4 MCTS + (1-alpha) * td0 outcome)
    alpha = float(args.value_alpha_mcts)
    vt_blend = alpha * gt_arr[:, 16:19] + (1.0 - alpha) * gt_arr[:, 0:3]
    vt_blend_sum = vt_blend.sum(axis=1, keepdims=True)
    vt_blend = np.divide(vt_blend, vt_blend_sum, out=vt_blend, where=vt_blend_sum > 0)
    gt_arr[:, 16:19] = vt_blend

    # Step 2: D4 canonical dedup + target averaging (canonicalizes duplicate policies into rep's frame!)
    if args.dedup:
        t1 = time.time()
        hashes, syms = d4_canonical_key_and_sym(own, opp)
        order = np.argsort(hashes, kind="mergesort")
        h_sorted = hashes[order]
        # Find group boundaries
        is_new = np.empty(len(h_sorted), dtype=bool)
        is_new[0] = True
        is_new[1:] = h_sorted[1:] != h_sorted[:-1]
        group_starts = np.flatnonzero(is_new)
        group_counts = np.diff(np.append(group_starts, len(h_sorted)))
        n_uniq = len(group_starts)
        n_dups = n0 - n_uniq

        # Representative index for each unique board (first occurrence)
        rep_idx = order[group_starts]
        # For groups with count > 1, average vt_blend and symmetry-aligned policy!
        multi_groups = np.flatnonzero(group_counts > 1)
        if len(multi_groups) > 0:
            for g in multi_groups:
                st = group_starts[g]
                cnt = group_counts[g]
                members = order[st : st + cnt]
                rep = members[0]
                rep_sym = int(syms[rep])
                # Map canonical -> rep frame: inv_perms[rep_sym]
                # Average value targets
                gt_arr[rep, 16:19] = gt_arr[members, 16:19].mean(axis=0)
                gt_arr[rep, 0:3] = gt_arr[members, 0:3].mean(axis=0)
                # Align each member's policy to canonical frame, average, then map back to rep frame
                acc_canon = np.zeros(225, dtype=np.float32)
                for m in members:
                    acc_canon += pt_f[m][perms[int(syms[m])]]
                acc_canon /= float(cnt)
                pt_f[rep] = acc_canon[inv_perms[rep_sym]]

        keep_mask = np.zeros(n0, dtype=bool)
        keep_mask[rep_idx] = True
        bin_arr = bin_arr[keep_mask]
        gi_arr = gi_arr[keep_mask]
        gt_arr = gt_arr[keep_mask]
        pt_f = pt_f[keep_mask]
        stones = stones[keep_mask]
        print(f"D4 Dedup: {n0:,} -> {len(gt_arr):,} unique (merged {n_dups:,} dups across {len(multi_groups):,} groups in {time.time()-t1:.1f}s)")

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

    # Step 6: Global shuffle & write 50k-row shards (keep full 22 packed planes? raw_npz.py only checks packed[:, :3]!)
    # Wait: verify raw_npz.py checks binaryInputNCHWPacked.shape[1] >= 3 (not == 22).
    # Keeping shape (N, 3, 29) satisfies `packed.shape[1] >= 3` and is 7x smaller!
    perm = rng.permutation(n_final)
    bin_arr = bin_arr[perm]
    gi_arr = gi_arr[perm]
    gt_arr = gt_arr[perm]
    pt_out = pt_out[perm]

    n_shards = (n_final + args.shard_size - 1) // args.shard_size
    for i in range(n_shards):
        s = i * args.shard_size
        e = min(n_final, s + args.shard_size)
        out_path = os.path.join(args.output_dir, f"clean_{i:04d}.npz")
        np.savez_compressed(
            out_path,
            binaryInputNCHWPacked=bin_arr[s:e],
            globalInputNC=gi_arr[s:e],
            globalTargetsNC=gt_arr[s:e],
            policyTargetsNCMove=pt_out[s:e],
        )

    print(
        f"Done! Wrote {n_shards} shards ({n_final:,} rows) to {args.output_dir} in {time.time()-t0:.1f}s.\n"
        f"Final target stats (td4 blend alpha={alpha}): W={gt_arr[:,16].mean():.3f}, L={gt_arr[:,17].mean():.3f}, D={gt_arr[:,18].mean():.3f}"
    )


if __name__ == "__main__":
    main()
