"""Nested row subsets of each Mix9 shard, retaining one common validation set."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

TRAIN = ("mcts_v5", "mcts_inc", "ab_w1", "ab_w2")
VAL = ("vdata_ab", "vdata_mcts")
ARMS = {"quarter": 4, "half": 2}


def selections(n, name, seed):
    key = hashlib.sha256(f"{seed}/{name}".encode()).digest()
    perm = np.random.Generator(np.random.PCG64(int.from_bytes(key, "big"))).permutation(n)
    if not n:
        raise ValueError("Empty shard")
    return {k: np.sort(perm[:max(1, n//d)]).astype("<i8") for k, d in ARMS.items()}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def split(task):
    src, output, seed = task
    name = f"{src.parent.name}/{src.name}"
    result = dict(name=name, sha256=digest(src))
    if src.parent.name in VAL:
        return result
    with np.load(src, allow_pickle=False) as data:
        arrays = dict(data)
    n = len(arrays["globalTargetsNC"])
    if any(len(v) != n for v in arrays.values()):
        raise ValueError(f"Inconsistent rows in {name}")
    result["full"] = dict(rows=n)
    for arm, idx in selections(n, name, seed).items():
        dest = output/arm/name
        with dest.open("xb") as f:
            np.savez(f, **{k: v[idx] for k, v in arrays.items()})
        result[arm] = dict(rows=len(idx), indices_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),
                           sha256=digest(dest))
        if hasattr(os, "posix_fadvise"):
            with dest.open("rb") as f:
                os.fsync(f.fileno())
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    src, out = args.data.resolve(), args.output.resolve()
    if out.is_relative_to(src) or args.workers < 1:
        p.error("Choose a separate output and positive worker count")
    files = []
    for group in TRAIN+VAL:
        shards = sorted((src/group).glob("*.npz"))
        if not shards:
            p.error(f"Missing {group} shards")
        files.extend(shards)
    out.mkdir(parents=True, exist_ok=False)
    for arm in ARMS:
        for group in TRAIN:
            (out/arm/group).mkdir(parents=True)
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(split, [(f, out, args.seed) for f in files]))
    counts = {arm: sum(r[arm]["rows"] for r in records if "full" in r)
              for arm in (*ARMS, "full")}
    manifest = dict(source=str(src), seed=args.seed, numpy=np.__version__, rows=counts, files=records)
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
