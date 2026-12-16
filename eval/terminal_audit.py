"""Audit a TD0 mix against matched b24 reanalysis without changing any labels."""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import tarfile

import numpy as np

from datagen.mix_terminal import mix, valid
from eval.oracle_audit import require_valid
from eval.sample_blend import source
from eval.stage_probe import boards


def align(archive, rows):
    pending = defaultdict(list)
    for i, row in enumerate(rows):
        name = row["shard"]
        if source(Path(name).parent.name) != row["bucket"]:
            raise ValueError(f"Wrong source for {row['id']}")
        pending[name].append((i, row["index"]))
    expected = boards(rows)
    td = np.full((len(rows), 19), np.nan, dtype=np.float32)
    with tarfile.open(archive) as tar:
        for m in tar:
            if m.name not in pending:
                continue
            selected = pending.pop(m.name)
            ids, idx = map(list, zip(*selected))
            if len(set(idx)) != len(idx) or min(idx) < 0:
                raise ValueError("Invalid sampled row indices")
            with np.load(io.BytesIO(tar.extractfile(m).read()), allow_pickle=False) as data:
                raw = data["binaryInputNCHWPacked"][idx, 1:3]
                own, opp = np.unpackbits(raw, axis=-1, count=225).transpose(1, 0, 2)
                if np.any(own & opp) or not np.array_equal(own+2*opp, expected[ids].reshape(-1, 225)):
                    raise ValueError(f"Board mismatch in {m.name}")
                td[ids] = data["globalTargetsNC"][idx, :19]
    if pending:
        raise ValueError(f"Missing shards: {list(pending)[:3]}")
    np.testing.assert_allclose(td[:, 16:19], [r["wld"] for r in rows], atol=1e-7)
    return td


def score(targets, rows, refs):
    if len(targets) != len(rows) or not rows:
        raise ValueError("Missing positions")
    for a, b in zip(rows, refs, strict=True):
        if any(a[k] != b[k] for k in ("id", "moves", "bucket")):
            raise ValueError("Expected the same positions and order")
    reference = np.array([r["oracle_wdl_stm"] for r in refs]) @ [1., .5, 0.]
    ok = valid(targets[:, :3])
    report = {}
    for group in sorted({r["bucket"] for r in rows}):
        mask = np.array([r["bucket"] == group for r in rows])
        n = int(mask.sum())
        stats = dict(n=n, fallback=int((mask & ~ok).sum()))
        for alpha in (0., .05, .10, .25, 1.):
            data = mix(targets[mask], alpha)[0]
            held = data[:, 16:19] @ [1., 0., .5]
            loss = (reference[mask]-held)**2
            if alpha == 0:
                baseline = loss
            delta = loss - baseline
            stats[f"{alpha:g}"] = dict(mse=loss.mean(), delta=delta.mean(),
                                      row_se=delta.std(ddof=1)/np.sqrt(n) if n > 1 else None)
        report[group] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "samples", "oracle", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    rows, refs = [[json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
                  for path in [args.samples, args.oracle]]
    require_valid(refs)
    report = score(align(args.archive, rows), rows, refs)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    for name, d in report.items():
        print(name, d["n"], d["fallback"], d["0"]["mse"], d["0.25"])


if __name__ == "__main__":
    main()
