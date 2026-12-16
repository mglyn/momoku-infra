"""Find exact D4 board overlap between a blended_v7 training corpus and evaluation sets."""

import argparse
import io
import json
import tarfile
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .stage_probe import boards
    from .sample_blend import source
else:
    from stage_probe import boards
    from sample_blend import source


def packed_keys(packed):
    """Preserve both STM-relative planes, clearing the seven padding bits per plane."""
    a = np.ascontiguousarray(packed).reshape(-1, 58).copy()
    a[:, [28, 57]] &= 128
    return a.view("V58").ravel().tolist()


def index_batch(lookup, planes, start):
    for view in (planes, planes[..., ::-1]):
        for i in range(4):
            rot = np.rot90(view, i, axes=(2, 3))
            keys = packed_keys(np.packbits(rot.reshape(len(rot), 2, 225), axis=-1))
            for pos, key in enumerate(keys, start):
                current = lookup.setdefault(key, pos)
                if current == pos:
                    continue
                if isinstance(current, int):
                    lookup[key] = [current, pos]
                elif current[-1] != pos:
                    current.append(pos)


def shards(path, validation):
    with tarfile.open(path) as tar:
        for m in tar:
            if not m.name.endswith(".npz"):
                continue
            group = source(Path(m.name).parent.name)
            if group.startswith("vdata") != validation:
                continue
            with np.load(io.BytesIO(tar.extractfile(m).read())) as data:
                yield m.name, group, data["binaryInputNCHWPacked"][:, 1:3, :]


def scan(archive, oracles):
    lookup, refs = {}, []
    for name, group, x in shards(archive, True):
        p = np.unpackbits(x, axis=2)[:, :, :225].reshape(-1, 2, 15, 15)
        index_batch(lookup, p, len(refs))
        refs.extend((group, name, i) for i in range(len(p)))
    for path in oracles:
        rows = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
        x = boards(rows)
        index_batch(lookup, np.stack([x == 1, x == 2], axis=1), len(refs))
        refs.extend((path.stem, r["bucket"], r["id"]) for r in rows)
    totals, overlap = Counter(), set()
    for name, group, a in shards(archive, False):
        totals[group] += len(a)
        for key in packed_keys(a):
            found = lookup.get(key)
            if isinstance(found, int):
                overlap.add(found)
            elif found is not None:
                overlap.update(found)
    if not refs or not totals:
        raise ValueError("Expected training and evaluation samples")
    hits = [refs[i] for i in sorted(overlap)]
    return dict(train=totals, evaluation=Counter(r[0] for r in refs),
                matched=Counter(r[0] for r in hits), excluded=hits)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--oracle", action="append", default=[], type=Path)
    p.add_argument("--exclusive-dir", type=Path, help="Write new JSONL copies excluding training matches")
    args = p.parse_args()
    if len({p.stem for p in args.oracle}) != len(args.oracle):
        p.error("Oracle stems must be unique")
    report = scan(args.archive, args.oracle)
    args.output.write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
    print({k: v for k, v in report.items() if k != "excluded"})
    if args.exclusive_dir:
        args.exclusive_dir.mkdir(parents=True, exist_ok=False)
        for path in args.oracle:
            exclude = {i for g, _, i in report["excluded"] if g == path.stem}
            lines = path.read_text(encoding="utf8").splitlines()
            keep = [s for s in lines if s.strip() and json.loads(s)["id"] not in exclude]
            (args.exclusive_dir / path.name).write_bytes(("\n".join(keep)+"\n").encode())
