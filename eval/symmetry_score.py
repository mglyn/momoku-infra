"""Measure score variation and ensemble gains under eight board symmetries."""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .nnue_bench import probe_momoku_weight
    from .oracle_audit import require_valid
    from .stage_probe import digest
else:
    from nnue_bench import probe_momoku_weight
    from oracle_audit import require_valid
    from stage_probe import digest


def transforms():
    base = np.arange(225).reshape(15, 15)
    for view in [base, base[:, ::-1]]:
        for i in range(4):
            layout = np.rot90(view, i).ravel()
            yield [f"{j%15},{j//15}" for j in np.argsort(layout)]


def predictions(engine, weight, rows):
    coords = [f"{i%15},{i//15}" for i in range(225)]
    all_scores = []
    for layout in transforms():
        mapping = dict(zip(coords, layout, strict=True))
        moves = [{"moves": [mapping[m] for m in row["moves"]]} for row in rows]
        pred = probe_momoku_weight(str(engine), str(weight), moves)
        all_scores.append([p["wdl"][0] + .5*p["wdl"][1] for p in pred])
    return np.array(all_scores).T


def stats(scores, targets):
    if scores.shape != (len(targets), 8) or not np.isfinite(scores).all():
        raise ValueError("Expected finite scores for every orientation")
    mse = ((scores-targets[:, None])**2).mean()
    averaged = ((scores.mean(1)-targets)**2).mean()
    variance = scores.var(1).mean()
    if not np.isclose(mse-averaged, variance, atol=1e-12, rtol=0):
        raise ValueError("Variance decomposition failed")
    return {"n": len(targets), "single_mse": ((scores[:, 0]-targets)**2).mean(),
            "orientation_mean_mse": mse, "ensemble_mse": averaged,
            "mean_variance": variance, "rms_jitter": float(np.sqrt(variance)),
            "mean_range": np.ptp(scores, axis=1).mean()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--bucket")
    p.add_argument("--weights", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(s) for s in args.oracle.read_text(encoding="utf8").splitlines() if s.strip()]
    require_valid(rows)
    if args.bucket:
        rows = [r for r in rows if r["bucket"] == args.bucket]
    if not rows:
        p.error("Empty position selection")
    targets = np.array([r["oracle_wdl_stm"] for r in rows]) @ [1, .5, 0]
    result = dict(engine=digest(args.engine), oracle=digest(args.oracle), bucket=args.bucket, metrics={})
    for spec in args.weights:
        label, path = spec.split("=", 1)
        if label in result["metrics"]:
            p.error("Duplicate model name")
        scores = predictions(args.engine, Path(path), rows)
        info = stats(scores, targets)
        info["sha256"] = digest(Path(path))
        result["metrics"][label] = info
        print(label, info, flush=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
