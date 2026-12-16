"""Paired differences between dense S1 models on identical external positions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .oracle_audit import require_valid
from .paired_weights import cluster, paired
from .s1_curve import metrics, square


def errors(rows, path):
    with np.load(path, allow_pickle=False) as raw:
        if raw["ids"].tolist() != [r["id"] for r in rows]:
            raise ValueError(f"Position ID mismatch in {path}")
        wdl, policy = raw["wdl"], raw["policy"]
    metrics(rows, wdl, policy)  # Also checks dimensions and normalization.
    best = np.array([square(r["oracle_mcts_policy"][0][0]) for r in rows])
    hit = np.argsort(-policy, axis=1, kind="stable")[:, :3] == best[:, None]
    target = np.array([r["oracle_wdl_stm"] for r in rows])
    return dict(mse=(((wdl-target) @ [1., .5, 0.])**2).tolist(),
                top1=hit[:, 0].astype(int).tolist(), top3=hit.any(1).astype(int).tolist())


def compare(rows, runs, name, step):
    groups = [cluster(r) for r in rows]
    data = {arm: errors(rows, runs/arm/"curve"/f"{name}-{step}.npz")
            for arm in ("quarter", "half", "full")}
    result = {}
    for a, b in (("quarter", "half"), ("half", "full"), ("quarter", "full")):
        result[f"{a}_to_{b}"] = {k: paired(data[a][k], data[b][k], groups) for k in data[a]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(s) for s in args.oracle.read_text(encoding="utf-8").splitlines() if s.strip()]
    require_valid(rows)
    record = dict(oracle_sha256=hashlib.sha256(args.oracle.read_bytes()).hexdigest(),
                  n=len(rows), clusters=len(set(map(cluster, rows))), steps={})
    for step in range(8192, 32769, 8192):
        record["steps"][step] = compare(rows, args.runs, args.oracle.stem, step)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(args.oracle.stem, record["steps"][32768]["half_to_full"]["mse"])


if __name__ == "__main__":
    main()
