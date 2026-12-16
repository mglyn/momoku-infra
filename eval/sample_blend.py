"""Stratified Mix9 training/validation label audit from a blended_v7 archive."""
import argparse
import io
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def source(name):
    if name in ("ab_w1", "ab_w2"):
        return "train_ab"
    if name in ("mcts_v5", "mcts_inc"):
        return "train_mcts"
    if name in ("vdata_ab", "vdata_mcts"):
        return name
    raise ValueError(name)


def terminal(board):
    windows = np.lib.stride_tricks.sliding_window_view(board, (5, 5))
    return any(np.all(x, axis=-1).any() for x in (
        np.lib.stride_tricks.sliding_window_view(board, 5, axis=0),
        np.lib.stride_tricks.sliding_window_view(board, 5, axis=1),
        np.diagonal(windows, axis1=2, axis2=3),
        np.diagonal(windows[..., ::-1], axis1=2, axis2=3)))


def draw(path, count, seed):
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    counts = defaultdict(Counter)
    with tarfile.open(path) as tar:
        for m in tar:
            if not m.name.endswith(".npz"):
                continue
            kind = source(Path(m.name).parent.name)
            with np.load(io.BytesIO(tar.extractfile(m).read())) as d:
                inp = d["binaryInputNCHWPacked"][:, 1:3]
                n = np.unpackbits(inp, axis=2)[:, :, :225].sum(2, dtype=np.int32)
                ply = n.sum(1)
                valid = (n[:, 0] == ply//2)
                mid = (ply >= 13) & (ply <= 45)
                counts[kind].update(total=len(inp), parity_mismatch=int((~valid).sum()),
                                    mid=int(mid.sum()), mid_mismatch=int((mid & ~valid).sum()))
                # Merge the lowest random priorities over shards, with spare rows for exclusions.
                priority = rng.random(len(inp))
                picked = []
                for k in range(13, 46):
                    pool = buckets[kind, k]
                    cutoff = pool[-1][0] if len(pool) >= count*3 else 1
                    ix = np.flatnonzero((ply == k) & valid & (priority < cutoff))
                    picked.extend(ix[np.argsort(priority[ix])[:count*3]])
                if not picked:
                    continue
                target = d["globalTargetsNC"][:, 16:19]
                policy = d["policyTargetsNCMove"][:, 0, :225]
                for i in picked:
                    buckets[kind, int(ply[i])].append((float(priority[i]), m.name, int(i),
                                    inp[i].copy(), target[i].copy(), policy[i].copy()))
                for k in range(13, 46):
                    pool = buckets[kind, k]
                    pool.sort(key=lambda r: r[0])
                    del pool[count*3:]
    rows = []
    seen = set()
    for (kind, k), pool in sorted(buckets.items()):
        used = 0
        for _, name, index, raw, wld, pol in pool:
            b = np.unpackbits(raw, axis=1)[:, :225].reshape(2, 15, 15)
            if np.any(b[0] & b[1]) or any(terminal(plane) for plane in b):
                continue
            key = min(np.rot90(t, j, axes=(1, 2)).tobytes()
                      for t in [b, b[:, :, ::-1]] for j in range(4))
            if key in seen:
                continue
            seen.add(key)
            # Packed inputs contain stones but no move history. Interleave by row-major order.
            sides = [list(np.flatnonzero(plane))[::-1] for plane in b]
            moves = []
            for i in range(k):
                cell = sides[(i ^ k) & 1].pop()
                moves.append(f"{cell%15},{cell//15}")
            assert np.isclose(wld.sum(), 1) and pol.sum() > 0
            assert not np.any(pol[b.any(0).ravel()])
            rows.append(dict(id=f"{kind}_{k}_{used}", bucket=kind, moves=moves,
                             shard=name, index=index, wld=wld.tolist(),
                             policy_top=np.argsort(-pol, kind="stable")[:3].tolist()))
            used += 1
            if used == count:
                break
        if used != count:
            raise ValueError((kind, k, used))
    if len(rows) != 4*33*count:
        raise ValueError("Missing data sources")
    return rows, counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261216)
    args = p.parse_args()
    rows, counts = draw(args.archive, args.count, args.seed)
    args.output.write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")
    print(json.dumps(counts, indent=2))
