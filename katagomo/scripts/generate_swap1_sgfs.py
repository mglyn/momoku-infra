#!/usr/bin/env python3
"""Generate a diverse 15x15 Freestyle Swap1 / Swap2 / Edge-Corner opening SGF pool
for KataGomo `startPosesFromSgfDir`.

Archetypes (all D4-deduplicated, optional held-out exclusion JSON):
  - 35% Wide-Split Swap1 (3 ply, bbox 6..13): distant stones across edges/corners/board
  - 25% Edge/Corner Swap1 Cluster (3 ply, bbox 2..6): anchored on border lines 0..2 / corners
  - 20% Edge-vs-Center Asymmetric Swap1 (3 ply): mixes border/corner stones with center region
  - 20% Sharp 5-ply Swap2 / Freestyle shapes (5 ply, bbox 3..10): edge/corner + mid-board

Each opening is stored as a child variation `(;AB[..][..]AW[..]PL[W])` inside multi-variation
SGF files so KataGomo `Sgf::iterAllUniquePositions` loads all 30,000 openings in <1 second
without cluttering ply-1/ply-2 intermediates.
"""

import argparse
import json
import os
import random


def xy_to_sgf(x: int, y: int) -> str:
    return chr(ord("a") + x) + chr(ord("a") + y)


def canonical_key(black_pts: list[tuple[int, int]], white_pts: list[tuple[int, int]]) -> tuple:
    """Exact D4-invariant canonical key for (black_pts, white_pts) on 15x15."""
    best = None
    for k in range(4):
        for flip in (False, True):
            def tf(pt):
                x, y = pt
                for _ in range(k):
                    x, y = 14 - y, x
                if flip:
                    x = 14 - x
                return (x, y)

            kb = tuple(sorted(tf(p) for p in black_pts))
            kw = tuple(sorted(tf(p) for p in white_pts))
            key = (kb, kw)
            if best is None or key < best:
                best = key
    return best


def rand_edge_point(rng: random.Random, max_dist: int = 2) -> tuple[int, int]:
    while True:
        x = rng.randint(0, 14)
        y = rng.randint(0, 14)
        if min(x, 14 - x, y, 14 - y) <= max_dist:
            return (x, y)


def rand_corner_point(rng: random.Random, max_dist: int = 3) -> tuple[int, int]:
    cx = rng.choice([0, 14])
    cy = rng.choice([0, 14])
    x = cx + rng.randint(0, max_dist) if cx == 0 else cx - rng.randint(0, max_dist)
    y = cy + rng.randint(0, max_dist) if cy == 0 else cy - rng.randint(0, max_dist)
    return (x, y)


def rand_center_point(rng: random.Random) -> tuple[int, int]:
    return (rng.randint(4, 10), rng.randint(4, 10))


def sample_near(rng: random.Random, anchor: tuple[int, int], radius: int, used: set) -> tuple[int, int]:
    ax, ay = anchor
    for _ in range(100):
        x = max(0, min(14, ax + rng.randint(-radius, radius)))
        y = max(0, min(14, ay + rng.randint(-radius, radius)))
        if (x, y) not in used:
            return (x, y)
    while True:
        p = (rng.randint(0, 14), rng.randint(0, 14))
        if p not in used:
            return p


def gen_wide_split_swap1(rng: random.Random):
    """3-ply Swap1 with wide board span (bbox 6..13), including opposite edges/corners."""
    for _ in range(100):
        p1 = rand_edge_point(rng, 2) if rng.random() < 0.7 else (rng.randint(0, 14), rng.randint(0, 14))
        p2 = (rng.randint(0, 14), rng.randint(0, 14))
        if p2 == p1:
            continue
        p3 = (rng.randint(0, 14), rng.randint(0, 14))
        if p3 in (p1, p2):
            continue
        pts = [p1, p2, p3]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        if 6 <= span <= 13:
            return [p1, p3], [p2]  # 2 Black, 1 White
    return [(0, 0), (13, 12)], [(7, 7)]


def gen_edge_corner_cluster(rng: random.Random):
    """3-ply Swap1 anchored on board edges or corners (bbox 2..6)."""
    for _ in range(100):
        anchor = rand_corner_point(rng, 3) if rng.random() < 0.55 else rand_edge_point(rng, 2)
        used = {anchor}
        p2 = sample_near(rng, anchor, 4, used); used.add(p2)
        p3 = sample_near(rng, anchor, 5, used)
        pts = [anchor, p2, p3]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        if 2 <= span <= 6:
            return [anchor, p3], [p2]
    return [(1, 1), (3, 2)], [(2, 3)]


def gen_edge_vs_center(rng: random.Random):
    """3-ply asymmetric Swap1 mixing edge/corner stone(s) with center stones."""
    for _ in range(100):
        if rng.random() < 0.5:
            b1 = rand_edge_point(rng, 2)
            b2 = rand_center_point(rng)
            w1 = rand_center_point(rng) if rng.random() < 0.6 else rand_edge_point(rng, 3)
        else:
            b1 = rand_edge_point(rng, 2)
            b2 = rand_corner_point(rng, 3)
            w1 = rand_center_point(rng)
        if len({b1, b2, w1}) == 3:
            return [b1, b2], [w1]
    return [(1, 7), (7, 7)], [(8, 8)]


def gen_sharp_5ply(rng: random.Random):
    """5-ply Swap2/Freestyle shape (3 Black, 2 White) spanning edge/corner + mid-board."""
    anchor = rand_edge_point(rng, 3) if rng.random() < 0.65 else rand_center_point(rng)
    used = {anchor}
    pts = [anchor]
    for idx in range(4):
        rad = 3 if idx < 2 else 5
        if idx == 3 and rng.random() < 0.35:
            # Occasional distant 4th/5th stone (Swap2 split)
            p = rand_edge_point(rng, 3) if rng.random() < 0.5 else (rng.randint(0, 14), rng.randint(0, 14))
            if p in used:
                p = sample_near(rng, anchor, rad, used)
        else:
            p = sample_near(rng, anchor, rad, used)
        used.add(p)
        pts.append(p)
    # 3 Black (pts 0,2,4), 2 White (pts 1,3) -> White to move
    return [pts[0], pts[2], pts[4]], [pts[1], pts[3]]


def load_excluded_keys(exclude_json_paths: list[str]) -> set:
    excluded = set()
    for p in exclude_json_paths:
        if not p or not os.path.exists(p):
            continue
        data = json.load(open(p, encoding="utf-8"))
        ops = data["openings"] if isinstance(data, dict) else data
        for o in ops:
            moves = o["moves"] if isinstance(o, dict) else o
            pts = [tuple(map(int, m.split(","))) for m in moves]
            # Exclude prefixes up to full opening length (3 and 5 ply)
            for k in (3, 5, len(pts)):
                if len(pts) >= k:
                    b = pts[0:k:2]
                    w = pts[1:k:2]
                    excluded.add(canonical_key(b, w))
    return excluded


def main():
    ap = argparse.ArgumentParser(description="Generate 15x15 Freestyle Swap1/Edge-Corner SGF startPoses pool")
    ap.add_argument("--output-dir", required=True, help="Output directory for .sgf files")
    ap.add_argument("--count", type=int, default=30000, help="Total unique openings to generate")
    ap.add_argument("--per-file", type=int, default=3000, help="Variations per SGF file")
    ap.add_argument("--exclude-json", nargs="*", default=[], help="Held-out opening JSONs to strictly exclude")
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    excluded = load_excluded_keys(args.exclude_json)
    print(f"Loaded {len(excluded)} excluded D4 canonical opening keys.")

    generators = [
        ("wide_split_swap1", 0.35, gen_wide_split_swap1),
        ("edge_corner_cluster", 0.25, gen_edge_corner_cluster),
        ("edge_vs_center", 0.20, gen_edge_vs_center),
        ("sharp_5ply", 0.20, gen_sharp_5ply),
    ]

    seen = set(excluded)
    openings = []
    counts = {name: 0 for name, _, _ in generators}

    for name, frac, fn in generators:
        target = int(round(args.count * frac))
        while counts[name] < target:
            b_pts, w_pts = fn(rng)
            key = canonical_key(b_pts, w_pts)
            if key in seen:
                continue
            seen.add(key)
            openings.append((b_pts, w_pts))
            counts[name] += 1

    rng.shuffle(openings)
    os.makedirs(args.output_dir, exist_ok=True)
    n_files = (len(openings) + args.per_file - 1) // args.per_file
    for fi in range(n_files):
        chunk = openings[fi * args.per_file : (fi + 1) * args.per_file]
        parts = ["(;GM[1]FF[4]SZ[15]"]
        for b_pts, w_pts in chunk:
            ab = "".join(f"[{xy_to_sgf(x, y)}]" for x, y in b_pts)
            aw = "".join(f"[{xy_to_sgf(x, y)}]" for x, y in w_pts)
            parts.append(f"(;AB{ab}AW{aw}PL[W])")
        parts.append(")\n")
        out_p = os.path.join(args.output_dir, f"swap1_pool_{fi:03d}.sgf")
        with open(out_p, "w", encoding="utf-8") as f:
            f.write("".join(parts))

    # Print spatial coverage summary
    n_edge = n_corner = n_wide = 0
    for b_pts, w_pts in openings:
        pts = b_pts + w_pts
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        if any(min(x, 14 - x, y, 14 - y) <= 2 for x, y in pts): n_edge += 1
        if any(min(x, 14 - x) <= 3 and min(y, 14 - y) <= 3 for x, y in pts): n_corner += 1
        if max(max(xs) - min(xs), max(ys) - min(ys)) >= 6: n_wide += 1

    N = len(openings)
    print(f"Wrote {N:,} unique Swap1/Edge-Corner openings across {n_files} SGF files in {args.output_dir}")
    print(f"  Mix: {counts}")
    print(f"  Edge (dist<=2): {100*n_edge/N:.1f}% | Corner (<=3,<=3): {100*n_corner/N:.1f}% | Wide (bbox>=6): {100*n_wide/N:.1f}%")


if __name__ == "__main__":
    main()
