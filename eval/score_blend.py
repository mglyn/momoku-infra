"""Compare blended TD4 targets and deployed models to matched MCTS reanalysis."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .nnue_bench import probe_momoku_weight
else:
    from nnue_bench import probe_momoku_weight


def cell(move):
    x, y = map(int, move.split(","))
    return x + y*15


def scores(samples, refs, predictions):
    if not samples or len(samples) != len(refs) or len({r["id"] for r in samples}) != len(samples):
        raise ValueError("Missing or duplicate rows")
    for s, r in zip(samples, refs):
        if any(s[k] != r[k] for k in ("id", "moves", "bucket")):
            raise ValueError("Sample/reference mismatch")
    oracle = np.array([r["oracle_wdl_stm"] for r in refs]) @ [1, .5, 0]
    move = np.array([cell(r["oracle_mcts_policy"][0][0]) for r in refs])
    label = np.array([s["wld"] for s in samples]) @ [1, 0, .5]
    data = {"blend": (label, np.array([s["policy_top"] for s in samples]))}
    for name, preds in predictions.items():
        score = np.array([p["wdl"] for p in preds]) @ [1, .5, 0]
        top = np.array([[cell(s) for s, _ in p["policy"][:3]] for p in preds])
        data[name] = (score, top)

    out = {}
    for group in ["all"] + sorted({r["bucket"] for r in refs}):
        idx = np.array([group == "all" or r["bucket"] == group for r in refs])
        by_group = out[group] = {"n": int(idx.sum())}
        for name, (score, top) in data.items():
            hits = top[idx] == move[idx, None]
            err = score[idx]-oracle[idx]
            by_group[name] = dict(oracle_mse=np.mean(err**2), label_mse=np.mean((score[idx]-label[idx])**2),
                                  bias=err.mean(), top1=hits[:, 0].mean(), top3=hits.any(1).mean())
            if "official" in data:
                diff = err**2 - (data["official"][0][idx]-oracle[idx])**2
                by_group[name].update(delta_mse=diff.mean(),
                                      row_se=diff.std(ddof=1)/np.sqrt(len(diff)))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--engine", required=True)
    p.add_argument("--weight", action="append", required=True, help="name=path")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    samples, refs = [[json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]
                     for path in [args.samples, args.oracle]]
    preds = {}
    for w in args.weight:
        name, path = w.split("=", 1)
        if name in preds or name == "blend":
            raise ValueError(name)
        preds[name] = probe_momoku_weight(args.engine, path, refs)
    report = scores(samples, refs, preds)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for group, result in report.items():
        print(group, result["n"])
        for name in ["blend", *preds]:
            r = result[name]
            print(name, *(round(r[k], 5) for k in ("oracle_mse", "label_mse", "top1", "top3")))
