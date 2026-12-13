#!/usr/bin/env python3
"""Generate and NN-filter a 100k balanced Freestyle 15x15 Swap1/Swap2 opening SGF pool.

Pipeline:
  1. Generate N_cand (default 220,000) D4-unique 3-ply and 5-ply candidates spanning
     all 5 Freestyle archetypes (wide-split Swap1, edge/corner cluster, edge-vs-center,
     sharp 5-ply Swap2, and classic near-center), strictly excluding held-out opening JSONs.
  2. Score every candidate via KataGomo `analysis` at `maxVisits=1` (pure raw NN forward
     pass, zero MCTS overhead, ~3,000-8,000 pos/s on RTX 5090D v2).
  3. Select the exact target count (default 100,000) with locked winrate distribution:
       - 80% Balanced (`winrate in [0.30, 0.70]`)
       - 20% Mildly tilted (`winrate in [0.15, 0.30) U (0.70, 0.85]`)
       -  0% Dead blowouts (`<0.15` or `>0.85`)
  4. Write multi-variation SGF files (`(;AB[..]AW[..]PL[W])`) for `startPosesFromSgfDir`.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time

GTP_COLS = "ABCDEFGHJKLMNOP"


def xy_to_gtp(x: int, y: int) -> str:
    return f"{GTP_COLS[x]}{15 - y}"


def xy_to_sgf(x: int, y: int) -> str:
    return chr(ord("a") + x) + chr(ord("a") + y)


def canonical_key(b_pts, w_pts):
    # Fast unrolled D4 canonicalization (8 symmetries, zero inner loops)
    syms = (
        (tuple(sorted(b_pts)), tuple(sorted(w_pts))),
        (tuple(sorted((14 - x, y) for x, y in b_pts)), tuple(sorted((14 - x, y) for x, y in w_pts))),
        (tuple(sorted((x, 14 - y) for x, y in b_pts)), tuple(sorted((x, 14 - y) for x, y in w_pts))),
        (tuple(sorted((14 - x, 14 - y) for x, y in b_pts)), tuple(sorted((14 - x, 14 - y) for x, y in w_pts))),
        (tuple(sorted((y, x) for x, y in b_pts)), tuple(sorted((y, x) for x, y in w_pts))),
        (tuple(sorted((14 - y, x) for x, y in b_pts)), tuple(sorted((14 - y, x) for x, y in w_pts))),
        (tuple(sorted((y, 14 - x) for x, y in b_pts)), tuple(sorted((y, 14 - x) for x, y in w_pts))),
        (tuple(sorted((14 - y, 14 - x) for x, y in b_pts)), tuple(sorted((14 - y, 14 - x) for x, y in w_pts))),
    )
    return min(syms)


def rand_edge(rng, max_d=2):
    while True:
        x, y = rng.randint(0, 14), rng.randint(0, 14)
        if min(x, 14 - x, y, 14 - y) <= max_d:
            return (x, y)


def rand_corner(rng, max_d=3):
    cx, cy = rng.choice([0, 14]), rng.choice([0, 14])
    x = cx + rng.randint(0, max_d) if cx == 0 else cx - rng.randint(0, max_d)
    y = cy + rng.randint(0, max_d) if cy == 0 else cy - rng.randint(0, max_d)
    return (x, y)


def rand_center(rng, lo=4, hi=10):
    return (rng.randint(lo, hi), rng.randint(lo, hi))


def sample_near(rng, anchor, radius, used):
    ax, ay = anchor
    for _ in range(80):
        x = max(0, min(14, ax + rng.randint(-radius, radius)))
        y = max(0, min(14, ay + rng.randint(-radius, radius)))
        if (x, y) not in used:
            return (x, y)
    while True:
        p = (rng.randint(0, 14), rng.randint(0, 14))
        if p not in used:
            return p


def gen_wide_split(rng):
    for _ in range(100):
        p1 = rand_edge(rng, 2) if rng.random() < 0.7 else (rng.randint(0, 14), rng.randint(0, 14))
        p2 = (rng.randint(0, 14), rng.randint(0, 14))
        p3 = (rng.randint(0, 14), rng.randint(0, 14))
        if len({p1, p2, p3}) < 3:
            continue
        xs = (p1[0], p2[0], p3[0]); ys = (p1[1], p2[1], p3[1])
        if 6 <= max(max(xs) - min(xs), max(ys) - min(ys)) <= 13:
            return [p1, p3], [p2]
    return [(0, 1), (13, 12)], [(7, 7)]


def gen_edge_corner(rng):
    # Mix 65% 3-ply + 35% 5-ply edge/corner clusters so D4 space is >10^7 (never saturates)
    is_5ply = rng.random() < 0.35
    for _ in range(100):
        a = rand_corner(rng, 3) if rng.random() < 0.55 else rand_edge(rng, 2)
        used = {a}
        p2 = sample_near(rng, a, 5, used); used.add(p2)
        p3 = sample_near(rng, a, 6, used); used.add(p3)
        if not is_5ply:
            xs = (a[0], p2[0], p3[0]); ys = (a[1], p2[1], p3[1])
            if 2 <= max(max(xs) - min(xs), max(ys) - min(ys)) <= 7:
                return [a, p3], [p2]
        else:
            p4 = sample_near(rng, a, 6, used); used.add(p4)
            p5 = sample_near(rng, a, 6, used)
            xs = (a[0], p2[0], p3[0], p4[0], p5[0]); ys = (a[1], p2[1], p3[1], p4[1], p5[1])
            if 2 <= max(max(xs) - min(xs), max(ys) - min(ys)) <= 8:
                return [a, p3, p5], [p2, p4]
    return [(1, 1), (3, 2)], [(2, 3)]


def gen_edge_center(rng):
    is_5ply = rng.random() < 0.25
    for _ in range(100):
        if rng.random() < 0.5:
            b1, b2, w1 = rand_edge(rng, 2), rand_center(rng), (rand_center(rng) if rng.random() < 0.6 else rand_edge(rng, 3))
        else:
            b1, b2, w1 = rand_edge(rng, 2), rand_corner(rng, 3), rand_center(rng)
        used = {b1, b2, w1}
        if len(used) < 3:
            continue
        if not is_5ply:
            return [b1, b2], [w1]
        w2 = sample_near(rng, b2, 4, used); used.add(w2)
        b3 = sample_near(rng, b1 if rng.random() < 0.5 else b2, 4, used)
        return [b1, b2, b3], [w1, w2]
    return [(1, 7), (7, 7)], [(8, 8)]


def gen_sharp_5ply(rng):
    a = rand_edge(rng, 3) if rng.random() < 0.65 else rand_center(rng)
    used = {a}; pts = [a]
    for idx in range(4):
        if idx == 3 and rng.random() < 0.35:
            p = rand_edge(rng, 3) if rng.random() < 0.5 else (rng.randint(0, 14), rng.randint(0, 14))
            if p in used:
                p = sample_near(rng, a, 5, used)
        else:
            p = sample_near(rng, a, 3 if idx < 2 else 5, used)
        used.add(p); pts.append(p)
    return [pts[0], pts[2], pts[4]], [pts[1], pts[3]]


def gen_near_center(rng):
    a = rand_center(rng, 5, 9)
    used = {a}; pts = [a]
    n_extra = 2 if rng.random() < 0.6 else 4
    for idx in range(n_extra):
        p = sample_near(rng, a, 3 if idx < 2 else 4, used)
        used.add(p); pts.append(p)
    return pts[0::2], pts[1::2]


def load_excluded(paths):
    excluded = set()
    for p in paths:
        if not p or not os.path.exists(p):
            continue
        data = json.load(open(p, encoding="utf-8"))
        ops = data["openings"] if isinstance(data, dict) else data
        for o in ops:
            moves = o["moves"] if isinstance(o, dict) else o
            pts = [tuple(map(int, m.split(","))) for m in moves]
            for k in (3, 5, len(pts)):
                if len(pts) >= k:
                    excluded.add(canonical_key(pts[0:k:2], pts[1:k:2]))
    return excluded


FAST_EVAL_CFG = """
logSearchInfo = false
logToStdout = false
nnMaxBatchSize = {batch_size}
nnCacheSizePowerOfTwo = 20
nnMutexPoolSizePowerOfTwo = 17
numAnalysisThreads = {threads}
numSearchThreadsPerAnalysisThread = 1
numNNServerThreadsPerModel = {nn_threads}
cudaUseFP16 = auto
cudaUseNHWC = auto
nnRandomize = false
rootNumSymmetriesToSample = 1
rootNoiseEnabled = false
reportAnalysisWinratesAs = SIDETOMOVE
useGraphSearch = false
"""


def main():
    ap = argparse.ArgumentParser(description="Build NN-filtered balanced 100k Swap1/Swap2 opening pool")
    ap.add_argument("--katago", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--candidates", type=int, default=2000000, help="Max candidates to generate/score before stopping")
    ap.add_argument("--chunk-size", type=int, default=150000, help="Streaming chunk size per scoring round")
    ap.add_argument("--target", type=int, default=100000)
    ap.add_argument("--balanced-frac", type=float, default=0.65, help="Share in [0.30, 0.70]")
    ap.add_argument("--mild-frac", type=float, default=0.25, help="Share in [0.15, 0.30) U (0.70, 0.85]")
    ap.add_argument("--extreme-frac", type=float, default=0.10, help="Share in <0.15 U >0.85 (superset coverage)")
    ap.add_argument("--per-file", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=85)
    ap.add_argument("--threads", type=int, default=170)
    ap.add_argument("--nn-threads", type=int, default=2)
    ap.add_argument("--exclude-json", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=20261214)
    args = ap.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    excluded = load_excluded(args.exclude_json)
    print(f"Excluded {len(excluded)} held-out D4 keys.", flush=True)

    archetypes = [
        ("wide_split", 0.30, gen_wide_split),
        ("edge_corner", 0.25, gen_edge_corner),
        ("edge_center", 0.20, gen_edge_center),
        ("sharp_5ply", 0.15, gen_sharp_5ply),
        ("near_center", 0.10, gen_near_center),
    ]

    n_bal_tgt = int(round(args.target * args.balanced_frac))
    n_mild_tgt = int(round(args.target * args.mild_frac))
    n_ext_tgt = args.target - n_bal_tgt - n_mild_tgt
    # Color-symmetric sub-targets so mean_wr stays near 0.50
    n_mild_lo_tgt = n_mild_tgt // 2
    n_mild_hi_tgt = n_mild_tgt - n_mild_lo_tgt
    n_ext_lo_tgt = n_ext_tgt // 2
    n_ext_hi_tgt = n_ext_tgt - n_ext_lo_tgt

    seen = set(excluded)
    balanced = []
    mild_lo, mild_hi = [], []
    ext_lo, ext_hi = [], []
    total_scored = 0

    cfg_text = FAST_EVAL_CFG.format(batch_size=args.batch_size, threads=args.threads, nn_threads=args.nn_threads)
    with tempfile.NamedTemporaryFile("w", suffix=".cfg", delete=False) as tf:
        tf.write(cfg_text)
        cfg_path = tf.name

    t_eval = time.time()
    try:
        proc = subprocess.Popen(
            [args.katago, "analysis", "-model", args.model, "-config", cfg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

        round_idx = 0
        while total_scored < args.candidates:
            need_bal = len(balanced) < n_bal_tgt
            need_mild = len(mild_lo) < n_mild_lo_tgt or len(mild_hi) < n_mild_hi_tgt
            need_ext = len(ext_lo) < n_ext_lo_tgt or len(ext_hi) < n_ext_hi_tgt
            if not (need_bal or need_mild or need_ext):
                break

            round_idx += 1
            chunk_n = min(args.chunk_size, args.candidates - total_scored)
            cands = []
            for name, frac, fn in archetypes:
                tgt = int(round(chunk_n * frac))
                got = 0
                attempts = 0
                max_attempts = tgt * 25
                while got < tgt and attempts < max_attempts:
                    attempts += 1
                    b_pts, w_pts = fn(rng)
                    key = canonical_key(b_pts, w_pts)
                    if key in seen:
                        continue
                    seen.add(key)
                    cands.append((name, b_pts, w_pts))
                    got += 1
            if not cands:
                break
            rng.shuffle(cands)

            def writer(batch):
                buf = []
                for idx, (_, b_pts, w_pts) in enumerate(batch):
                    moves = []
                    for i in range(len(b_pts)):
                        moves.append(["B", xy_to_gtp(*b_pts[i])])
                        if i < len(w_pts):
                            moves.append(["W", xy_to_gtp(*w_pts[i])])
                    req = {
                        "id": str(idx),
                        "rules": {"basicRule": "FREESTYLE"},
                        "boardXSize": 15,
                        "boardYSize": 15,
                        "moves": moves,
                        "maxVisits": 1,
                    }
                    buf.append(json.dumps(req))
                    if len(buf) >= 1024:
                        proc.stdin.write("\n".join(buf) + "\n")
                        proc.stdin.flush()
                        buf.clear()
                if buf:
                    proc.stdin.write("\n".join(buf) + "\n")
                    proc.stdin.flush()

            wt = threading.Thread(target=writer, args=(cands,), daemon=True)
            wt.start()

            got_resp = 0
            while got_resp < len(cands):
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("KataGomo analysis exited unexpectedly")
                if not line.strip():
                    continue
                r = json.loads(line)
                if "error" in r:
                    raise RuntimeError(f"KataGomo error: {r}")
                idx = int(r["id"])
                wr = float(r["rootInfo"]["winrate"])
                item = cands[idx]
                if 0.30 <= wr <= 0.70:
                    balanced.append((item, wr))
                elif 0.15 <= wr < 0.30:
                    mild_lo.append((item, wr))
                elif 0.70 < wr <= 0.85:
                    mild_hi.append((item, wr))
                elif wr < 0.15:
                    if len(ext_lo) < n_ext_lo_tgt * 2:
                        ext_lo.append((item, wr))
                else:
                    if len(ext_hi) < n_ext_hi_tgt * 2:
                        ext_hi.append((item, wr))
                got_resp += 1

            wt.join(timeout=30)
            total_scored += len(cands)
            el = time.time() - t_eval
            print(
                f"  Round {round_idx}: scored {total_scored:,} ({total_scored/el:,.0f} pos/s, {el:.1f}s) | "
                f"bal={len(balanced):,}/{n_bal_tgt:,} mild={len(mild_lo):,}+{len(mild_hi):,}/{n_mild_tgt:,} "
                f"ext={len(ext_lo):,}+{len(ext_hi):,}/{n_ext_tgt:,}",
                flush=True,
            )

        proc.stdin.close()
        proc.wait(timeout=30)
    finally:
        if os.path.exists(cfg_path):
            os.unlink(cfg_path)

    print(
        f"Final bucket pool after {total_scored:,} scored: "
        f"balanced={len(balanced):,} ({100*len(balanced)/max(total_scored,1):.2f}%), "
        f"mild_lo={len(mild_lo):,}, mild_hi={len(mild_hi):,}, ext_lo={len(ext_lo):,}, ext_hi={len(ext_hi):,}",
        flush=True,
    )

    rng.shuffle(balanced)
    rng.shuffle(mild_lo); rng.shuffle(mild_hi)
    rng.shuffle(ext_lo); rng.shuffle(ext_hi)

    pick_bal = balanced[:n_bal_tgt]
    pick_mild = mild_lo[:n_mild_lo_tgt] + mild_hi[:n_mild_hi_tgt]
    if len(pick_mild) < n_mild_tgt:
        extra_mild = mild_lo[n_mild_lo_tgt:] + mild_hi[n_mild_hi_tgt:]
        rng.shuffle(extra_mild)
        pick_mild.extend(extra_mild[: n_mild_tgt - len(pick_mild)])
    pick_ext = ext_lo[:n_ext_lo_tgt] + ext_hi[:n_ext_hi_tgt]
    if len(pick_ext) < n_ext_tgt:
        extra_ext = ext_lo[n_ext_lo_tgt:] + ext_hi[n_ext_hi_tgt:]
        rng.shuffle(extra_ext)
        pick_ext.extend(extra_ext[: n_ext_tgt - len(pick_ext)])

    selected = pick_bal + pick_mild + pick_ext
    if len(selected) < args.target:
        print(f"WARNING: target {args.target:,} not fully reached (got {len(selected):,}); backfilling.", flush=True)
        leftovers = balanced[n_bal_tgt:] + mild_lo[n_mild_lo_tgt:] + mild_hi[n_mild_hi_tgt:] + ext_lo[n_ext_lo_tgt:] + ext_hi[n_ext_hi_tgt:]
        rng.shuffle(leftovers)
        selected.extend(leftovers[: args.target - len(selected)])
    rng.shuffle(selected)

    os.makedirs(args.output_dir, exist_ok=True)
    # Remove old sgfs if overwriting
    for old_f in os.listdir(args.output_dir):
        if old_f.endswith(".sgf"):
            os.unlink(os.path.join(args.output_dir, old_f))

    n_files = (len(selected) + args.per_file - 1) // args.per_file
    for fi in range(n_files):
        chunk = selected[fi * args.per_file : (fi + 1) * args.per_file]
        parts = ["(;GM[1]FF[4]SZ[15]"]
        for (_, b_pts, w_pts), _ in chunk:
            ab = "".join(f"[{xy_to_sgf(x, y)}]" for x, y in b_pts)
            aw = "".join(f"[{xy_to_sgf(x, y)}]" for x, y in w_pts)
            parts.append(f"(;AB{ab}AW{aw}PL[W])")
        parts.append(")\n")
        with open(os.path.join(args.output_dir, f"swap1_gold_{fi:03d}.sgf"), "w", encoding="utf-8") as f:
            f.write("".join(parts))

    # Final spatial + archetype + balance summary
    from collections import Counter
    arch_c = Counter(it[0] for it, _ in selected)
    wrs = [wr for _, wr in selected]
    n_edge = n_corner = n_wide = 0
    for (_, b_pts, w_pts), _ in selected:
        pts = b_pts + w_pts
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        if any(min(x, 14 - x, y, 14 - y) <= 2 for x, y in pts): n_edge += 1
        if any(min(x, 14 - x) <= 3 and min(y, 14 - y) <= 3 for x, y in pts): n_corner += 1
        if max(max(xs) - min(xs), max(ys) - min(ys)) >= 6: n_wide += 1

    N = len(selected)
    n_bal_out = sum(0.30 <= w <= 0.70 for w in wrs)
    n_mild_out = sum((0.15 <= w < 0.30) or (0.70 < w <= 0.85) for w in wrs)
    n_ext_out = N - n_bal_out - n_mild_out
    print(f"Wrote {N:,} gold superset openings across {n_files} SGFs in {args.output_dir} (total {time.time()-t0:.1f}s)")
    print(f"  Archetypes: {dict(arch_c)}")
    print(f"  Winrate mix: balanced={100*n_bal_out/N:.1f}%, mild={100*n_mild_out/N:.1f}%, extreme={100*n_ext_out/N:.1f}%, mean_wr={sum(wrs)/N:.3f}")
    print(f"  Spatial: Edge={100*n_edge/N:.1f}%, Corner={100*n_corner/N:.1f}%, Wide(bbox>=6)={100*n_wide/N:.1f}%")


if __name__ == "__main__":
    main()
