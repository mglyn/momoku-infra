"""Create an immutable-input Mix9 ablation with partial TD0 on MCTS training rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

MCTS = ("mcts_inc", "mcts_v5")
UNCHANGED = ("ab_w1", "ab_w2", "vdata_ab", "vdata_mcts")


def valid(wld):
    return (np.isfinite(wld).all(1) & (wld.min(1) >= 0)
            & (np.abs(wld.sum(1)-1) < 1e-5))


def mix(targets, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Fraction must be in [0,1]")
    if targets.ndim != 2 or targets.shape[1] < 19 or targets.dtype != np.float32:
        raise ValueError("Expected packed float32 global targets with TD4")
    old = targets[:, 16:19]
    if not valid(old).all():
        raise ValueError("Invalid TD4 targets")
    final = targets[:, :3]
    mask = valid(final)
    out = targets.copy()
    out[mask, 16:19] = (1-fraction)*old[mask] + fraction*final[mask]
    if not valid(out[:, 16:19]).all():
        raise ValueError("Non-normalized result")
    return out, mask


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(job):
    src, dest, fraction = job
    result = {"name": f"{src.parent.name}/{src.name}", "source_sha256": digest(src)}
    if src.parent.name in UNCHANGED:
        shutil.copyfile(src, dest)
        if digest(dest) != result["source_sha256"]:
            raise ValueError(f"Copy failure: {dest}")
        result["unchanged"] = True
    elif src.parent.name in MCTS:
        with np.load(src, allow_pickle=False) as data:
            fields = dict(data)
        original = fields["globalTargetsNC"]
        altered, mask = mix(original, fraction)
        fields["globalTargetsNC"] = altered
        # Keep arrays in the original order and avoid re-quantizing the policies.
        with dest.open("xb") as f:
            np.savez(f, **fields)
        with np.load(dest, allow_pickle=False) as verify:
            if list(verify) != list(fields):
                raise ValueError("Changed array layout")
            for key, array in fields.items():
                if not np.array_equal(verify[key], array, equal_nan=True):
                    raise ValueError(f"Failed round trip: {src} {key}")
        result.update(rows=len(original), valid_td0=int(mask.sum()), fallback=int((~mask).sum()),
                      changed=int(np.any(original[:, 16:19] != altered[:, 16:19], axis=1).sum()))
    else:
        raise ValueError(src)
    return dict(result, output_sha256=digest(dest))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--fraction", type=float, default=.25)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    if not 0 <= args.fraction <= 1 or args.workers < 1:
        p.error("Invalid fraction or worker count")
    if args.output.resolve().is_relative_to(args.data.resolve()):
        p.error("Choose an output outside the input tree")
    jobs = []
    for group in MCTS+UNCHANGED:
        names = sorted((args.data / group).glob("*.npz"))
        if not names:
            p.error(f"No shards for {group}")
        jobs.extend((src, args.output / group / src.name, args.fraction) for src in names)
    args.output.mkdir(parents=True, exist_ok=False)
    for group in MCTS+UNCHANGED:
        (args.output / group).mkdir()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        shards = []
        for result in pool.map(convert, jobs):
            shards.append(result)
            if len(shards) % 25 == 0:
                print("Verified", len(shards), "of", len(jobs), flush=True)
    sums = {k: sum(row.get(k, 0) for row in shards)
            for k in ("rows", "valid_td0", "fallback", "changed")}
    report = dict(fraction=args.fraction, counts=sums, shards=shards)
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2)+"\n")
    print(sums, flush=True)


if __name__ == "__main__":
    main()
