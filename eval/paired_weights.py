"""Paired weight diagnostics with opening/game clustered standard errors."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

if __package__:
    from .nnue_bench import probe_momoku_weight
    from .oracle_audit import require_valid
else:
    from nnue_bench import probe_momoku_weight
    from oracle_audit import require_valid


def cluster(row):
    """Keep related plies and both colors together using the benchmark IDs."""
    name = row["id"]
    if re.fullmatch(r"op_stc_\d+", name):
        return name
    match = re.fullmatch(r"(?:mid|end)_g(\d+)_[bw]_\d+", name)
    if match:
        return "game_" + match[1]
    match = re.fullmatch(r"(stc-.+)_(?:black|white)_(?:base|cand)_\d+", name)
    if match:
        return match[1]
    raise ValueError(f"Unknown cluster for position {name!r}")


def paired(a, b, groups):
    """Mean per-position delta with a cluster-sandwich standard error."""
    deltas = [y-x for x, y in zip(a, b, strict=True)]
    avg = statistics.fmean(deltas)
    centered = defaultdict(float)
    for d, g in zip(deltas, groups, strict=True):
        centered[g] += d-avg
    k = len(centered)
    result = dict(base=statistics.fmean(a), candidate=statistics.fmean(b), delta=avg,
                  positive=sum(d > 0 for d in deltas), negative=sum(d < 0 for d in deltas))
    if k >= 2:
        se = math.sqrt(k/(k-1) * sum(v*v for v in centered.values())) / len(deltas)
        result["cluster_se"] = se
        result["approx95"] = [avg-1.96*se, avg+1.96*se]
    return result


def predictions(rows, preds):
    data = []
    for row, pred in zip(rows, preds, strict=True):
        w, d, _ = row["oracle_wdl_stm"]
        pw, pd, _ = pred["wdl"]
        moves = [m for m, _ in pred["policy"]]
        target = row["oracle_mcts_policy"][0][0]
        score = pw+.5*pd
        data.append(dict(mse=(score-w-.5*d)**2, top1=int(target == moves[0]),
                         top3=int(target in moves[:3]), score=score, best=moves[0]))
    return data


def evaluate(rows, base, candidate):
    a, b = (predictions(rows, x) for x in (base, candidate))
    clusters = list(map(cluster, rows))
    selections = {"all": list(range(len(rows)))}
    for i, row in enumerate(rows):
        selections.setdefault(row["bucket"], []).append(i)
    report = {}
    for name, idx in selections.items():
        groups = [clusters[i] for i in idx]
        result = dict(n=len(idx), clusters=len(set(groups)),
                      changed_top1=sum(a[i]["best"] != b[i]["best"] for i in idx),
                      score_mae=statistics.fmean(abs(a[i]["score"]-b[i]["score"]) for i in idx))
        for key in ("mse", "top1", "top3"):
            result[key] = paired([a[i][key] for i in idx], [b[i][key] for i in idx], groups)
        report[name] = result
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "base", "candidate", "oracle", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(line) for line in args.oracle.read_text(encoding="utf8").splitlines()
            if line.strip()]
    require_valid(rows)
    hashes = {k: hashlib.sha256(getattr(args, k).read_bytes()).hexdigest()
              for k in ("engine", "base", "candidate", "oracle")}
    predictions_by_weight = [probe_momoku_weight(str(args.engine), str(w), rows)
                             for w in (args.base, args.candidate)]
    report = evaluate(rows, *predictions_by_weight)
    args.output.write_text(json.dumps(dict(sha256=hashes, metrics=report),
                                      indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["all"]))


if __name__ == "__main__":
    main()
