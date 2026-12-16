"""Measure line-reversal error on actual 15x15 positions in exported Mix9sVQ files."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np


ARCH = 0x84A071FE ^ (4 << 20) ^ (8 << 14) ^ (4 << 8) ^ 8
N_SHAPES = 442503
PACKED = 2 * 65536 * 64 * 10 // 8
PAYLOAD = 12409180


def decode_books(data):
    # See Momoku src/nnue/weights.cpp: four signed 10-bit integers per five bytes.
    groups = np.frombuffer(data, dtype=np.uint8).reshape(-1, 5).astype(np.uint16)
    codes = np.empty((len(groups), 4), dtype=np.int16)
    for i in range(4):
        bits = (groups[:, i] >> (2*i)) | (groups[:, i+1] << (8-2*i))
        codes[:, i] = ((bits & 1023) ^ 512).astype(np.int16) - 512
    return codes


def read_tables(path):
    import lz4.frame
    with lz4.frame.open(path, "rb") as f:
        magic, arch, rules, sizes, desc = struct.unpack("<5I", f.read(20))
        if (magic != 0xACD8CC6A or arch != ARCH or not rules & 1
                or not sizes & (1 << 14) or desc > 1 << 20):
            raise ValueError(f"Expected Freestyle 15x15 Mix9sVQ: {path}")
        f.read(desc)
        data = f.read(PAYLOAD + 1)
    if len(data) != PAYLOAD:
        raise ValueError(f"Wrong Mix9sVQ payload size: {len(data)}")
    books = decode_books(memoryview(data)[:PACKED]).reshape(2, 65536, 64)
    ids = np.frombuffer(data, "<u2", 2*N_SHAPES, PACKED).reshape(2, N_SHAPES)
    return books, ids


def border(left, right):
    # Missing cells on each side of the center, in the engine's base-three code.
    if right == 0:
        return 0 if left == 0 else 2*3**11 + sum(3**(11-i) for i in range(1, left))
    low, high = min(left, right), min(left, right-1)
    return (3**11 + 2*sum(3**i for i in range(low))
            + 2*sum(3**(10-i) for i in range(high))
            + sum(3**i for i in range(low, right-1))
            + sum(3**(10-i) for i in range(high, left-1)))


def encode(boards):
    """Return (board, direction, y, x) line codes, with 1 for side to move."""
    y, x = np.indices((15, 15))
    pad = np.pad(boards, ((0, 0), (5, 5), (5, 5)), constant_values=-1)
    edges = np.array([[border(a, b) for b in range(6)] for a in range(6)])
    codes = []
    for dx, dy in ((1, 0), (0, 1), (1, -1), (1, 1)):
        cells = [pad[:, 5+y+i*dy, 5+x+i*dx] for i in range(-5, 6)]
        left = np.sum(np.array(cells[:5])[:, 0] < 0, axis=0)
        right = np.sum(np.array(cells[6:])[:, 0] < 0, axis=0)
        code = np.broadcast_to(edges[left, right], boards.shape).copy()
        # The engine measures distance from a stone to the affected center.
        for i, cell in enumerate(reversed(cells)):
            code += np.maximum(cell, 0).astype(np.int32) * 3**i
        codes.append(code)
    return np.stack(codes, axis=1)


def midgames(path):
    boards = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["bucket"] != "midgame_13_45":
                continue
            board = np.zeros((15, 15), dtype=np.int8)
            for ply, move in enumerate(row["moves"]):
                x, y = map(int, move.split(","))
                if not (0 <= x < 15 and 0 <= y < 15) or board[y, x]:
                    raise ValueError(f"Invalid move {move} in {row['id']}")
                board[y, x] = 1 + ((ply ^ len(row["moves"])) & 1)
            boards.append(board)
    return np.stack(boards)


def probe(boards, weights):
    forward = encode(boards)
    reverse = encode(boards[:, ::-1, ::-1])[:, :, ::-1, ::-1]
    results = {}
    for path in weights:
        books, ids = read_tables(path)
        result = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for idx, key in enumerate(("orthogonal", "diagonal")):
            pair = slice(idx*2, idx*2+2)
            pairs = forward[:, pair].ravel()*np.int64(N_SHAPES) + reverse[:, pair].ravel()
            unique, counts = np.unique(pairs, return_counts=True)
            a, b = ids[idx, unique // N_SHAPES], ids[idx, unique % N_SHAPES]
            x, y = books[idx, a].astype(np.float64), books[idx, b].astype(np.float64)
            energy = np.sum((x*x + y*y)/2, axis=1) @ counts
            if energy <= 0:
                raise ValueError(f"Zero feature energy in {path} {key}")
            result[key] = {
                "lines": int(counts.sum()),
                "same_code_fraction": float(counts[a == b].sum()/counts.sum()),
                "relative_rms": float(np.sqrt((np.sum((x-y)**2, axis=1) @ counts)/energy)),
            }
        results[str(path)] = result
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path, nargs="+")
    args = parser.parse_args()
    boards = midgames(args.oracle)
    print(json.dumps({"positions": len(boards),
                      "oracle_sha256": hashlib.sha256(args.oracle.read_bytes()).hexdigest(),
                      "models": probe(boards, args.weights)}, indent=2))
