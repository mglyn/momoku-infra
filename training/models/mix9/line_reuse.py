"""Count exact per-batch line shapes before the directional tower and VQ."""

import argparse
import json
from pathlib import Path

import numpy as np


def sample_boards(data, rng, count):
    # Uniformly sample rows from a pool of shards across all training sources.
    # Each batch has random D4 augmentation, without validation or match inputs.
    groups = []
    for key in ("mcts_v5", "mcts_inc", "ab_w1", "ab_w2"):
        paths = sorted((data / key).glob("*.npz"))
        if not paths:
            raise ValueError(f"Missing training shards for {key}")
        groups.extend(paths)
    picked = rng.choice(groups, size=min(24, len(groups)), replace=False)
    packed = []
    for path in picked:
        with np.load(path, allow_pickle=False) as d:
            packed.append(d["binaryInputNCHWPacked"][:, 1:3])
    pool = np.concatenate(packed)
    sample = pool[rng.choice(len(pool), size=count, replace=False)]
    planes = np.unpackbits(sample, axis=2, count=225, bitorder="big")
    boards = planes.reshape(-1, 2, 15, 15).astype(np.int8)
    choices = rng.integers(8, size=count)
    for i in range(8):
        selected = boards[choices == i]
        if i >= 4:
            selected = selected[..., ::-1]
        boards[choices == i] = np.rot90(selected, i % 4, axes=(-2, -1))
    return boards, [f"{p.parent.name}/{p.name}" for p in picked]


def measure(boards, batch_size):
    from line_encoding_cpp import transform_boards_to_line_encoding

    if len(boards) % batch_size:
        raise ValueError("Expected a whole number of batches")
    results = {}
    for length in (3, 5, 7, 9, 11):
        counts = []
        codes = np.empty((batch_size, 4, 15, 15), dtype=np.int32)
        for i in range(0, len(boards), batch_size):
            transform_boards_to_line_encoding(boards[i:i+batch_size], codes, length, raw_code=False)
            counts.append([len(np.unique(codes[:, :2])), len(np.unique(codes[:, 2:]))])
        median = np.median(counts, axis=0)
        results[length] = dict(orthogonal_median=median[0], diagonal_median=median[1],
                               unique_fraction=float(np.median(np.sum(counts, axis=1))) / codes.size)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20261216)
    args = parser.parse_args()
    boards, files = sample_boards(args.data, np.random.default_rng(args.seed), args.batch_size * args.batches)
    print(json.dumps(dict(batch_size=args.batch_size, batches=args.batches, seed=args.seed,
                          shapes=measure(boards, args.batch_size), files=files), indent=2))
