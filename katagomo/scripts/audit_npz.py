#!/usr/bin/env python3
"""Audit KataGomo Freestyle 15x15 .npz datasets (distribution, TD targets, policy, D4 duplicates)."""

import argparse
import glob
import os
import numpy as np


def d4_canonical_hashes(own: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """Compute a fast 64-bit canonical hash invariant under all 8 D4 board symmetries.

    own, opp: uint8 arrays of shape (N, 15, 15) with values in {0, 1}.
    """
    n = own.shape[0]
    rng = np.random.default_rng(0x5EED123456789ABC)
    w_own = rng.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)
    w_opp = rng.integers(1, (1 << 63) - 1, size=(15, 15), dtype=np.uint64)

    # Flatten per-symmetry weights (8, 225)
    sym_own = []
    sym_opp = []
    for k in range(4):
        ro = np.rot90(w_own, k)
        rp = np.rot90(w_opp, k)
        sym_own.append(ro.reshape(-1))
        sym_opp.append(rp.reshape(-1))
        sym_own.append(np.fliplr(ro).reshape(-1))
        sym_opp.append(np.fliplr(rp).reshape(-1))

    own_f = own.reshape(n, 225).astype(np.uint64)
    opp_f = opp.reshape(n, 225).astype(np.uint64)

    best = np.full(n, np.uint64((1 << 64) - 1), dtype=np.uint64)
    for wo, wp in zip(sym_own, sym_opp):
        # Modular 64-bit inner product (uint64 overflow wraps mod 2^64)
        h = (own_f @ wo) ^ ((opp_f @ wp) * np.uint64(0x9E3779B97F4A7C15))
        best = np.minimum(best, h)
    return best


def main():
    ap = argparse.ArgumentParser(description="Audit KataGomo .npz dataset statistics")
    ap.add_argument("dirs", nargs="+", help="One or more directories containing .npz shards")
    ap.add_argument("--max-files", type=int, default=0, help="Limit number of files inspected (0=all)")
    ap.add_argument("--check-dups", action="store_true", help="Compute exact D4 canonical duplicate rate")
    args = ap.parse_args()

    files = []
    for d in args.dirs:
        if os.path.isfile(d):
            files.append(d)
        else:
            files.extend(sorted(glob.glob(os.path.join(d, "*.npz"))))
    if args.max_files > 0:
        files = files[: args.max_files]
    assert files, f"No .npz files found in {args.dirs}"

    total_rows = 0
    nonzero_policy = 0
    stones_list, td0_list, td4_list, ent_list, top1_list, tail_list = [], [], [], [], [], []
    hashes_list = []

    for f in files:
        with np.load(f, allow_pickle=False) as d:
            b = np.unpackbits(d["binaryInputNCHWPacked"][:, :3], axis=2, count=225, bitorder="big")
            own = b[:, 1, :]
            opp = b[:, 2, :]
            stones = (own + opp).sum(axis=1)
            gt = d["globalTargetsNC"]
            pt = d["policyTargetsNCMove"][:, 0, :225].astype(np.float64)
            nonzero_policy += int(np.count_nonzero(pt))
            s = pt.sum(axis=1, keepdims=True)
            p = np.divide(pt, s, out=np.zeros_like(pt), where=s > 0)
            ent = -(np.where(p > 0, p * np.log(np.maximum(p, 1e-12)), 0.0)).sum(axis=1)
            top1 = p.max(axis=1)
            tail = (p * (p < 0.005)).sum(axis=1)

            total_rows += len(stones)
            stones_list.append(stones)
            td0_list.append(gt[:, 0:3])
            td4_list.append(gt[:, 16:19])
            ent_list.append(ent)
            top1_list.append(top1)
            tail_list.append(tail)

            if args.check_dups:
                hashes_list.append(d4_canonical_hashes(own.reshape(-1, 15, 15), opp.reshape(-1, 15, 15)))

    stones = np.concatenate(stones_list)
    td0 = np.concatenate(td0_list)
    td4 = np.concatenate(td4_list)
    ent = np.concatenate(ent_list)
    top1 = np.concatenate(top1_list)
    tail = np.concatenate(tail_list)

    print(f"Files: {len(files)}, Total rows: {total_rows:,}")
    print(f"Mean nonzero policy cells per row (225 board cells): {nonzero_policy / total_rows:.4f}")
    print(
        f"Stones on board: min={stones.min()}, p10={np.percentile(stones, 10):.1f}, "
        f"median={np.median(stones):.1f}, p90={np.percentile(stones, 90):.1f}, max={stones.max()}"
    )
    bins = [0, 5, 10, 20, 40, 80, 120, 226]
    hist, _ = np.histogram(stones, bins=bins)
    print("Ply/stone buckets:")
    for i in range(len(hist)):
        print(f"  {bins[i]:3d}-{bins[i+1]-1:3d}: {hist[i]:9,d} ({100.0*hist[i]/total_rows:5.1f}%)")

    for name, arr in [("td_level=0 (game outcome)", td0), ("td_level=4 (MCTS root)", td4)]:
        hard01 = (np.isclose(arr[:, 0], 0.0) | np.isclose(arr[:, 0], 1.0)).mean() * 100.0
        decisive = (np.abs(arr[:, 0] - arr[:, 1]) > 0.99).mean() * 100.0
        print(
            f"{name}: mean W={arr[:,0].mean():.3f}, L={arr[:,1].mean():.3f}, D={arr[:,2].mean():.3f} "
            f"| hard_0/1={hard01:.1f}% | decisive={decisive:.1f}%"
        )

    print(
        f"Policy: mean_entropy={ent.mean():.3f}, median={np.median(ent):.3f} | "
        f"top1_mean={top1.mean():.3f}, top1_med={np.median(top1):.3f} | "
        f"prob_mass(<0.5%)={tail.mean()*100:.2f}%"
    )

    if args.check_dups:
        h = np.concatenate(hashes_list)
        uniq, counts = np.unique(h, return_counts=True)
        dup_rows = total_rows - len(uniq)
        print(
            f"D4 Canonical Dedup: unique={len(uniq):,}/{total_rows:,} "
            f"({100.0*len(uniq)/total_rows:.2f}% unique, {dup_rows:,} duplicate rows, max_repeat={counts.max()})"
        )
        # Repeat breakdown by stone count
        for lo, hi in [(0, 9), (10, 19), (20, 225)]:
            m = (stones >= lo) & (stones <= hi)
            if np.any(m):
                u = len(np.unique(h[m]))
                print(f"  stones {lo:3d}-{hi:3d}: {u:,}/{m.sum():,} unique ({100.0*u/m.sum():.1f}%)")


if __name__ == "__main__":
    main()
