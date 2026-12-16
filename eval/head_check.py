"""Check that value-only, policy-only and joint exports isolate the intended tensors."""
import argparse
import json
from pathlib import Path

if __package__:
    from .nnue_bench import probe_momoku_weight, score_subset
    from .oracle_audit import require_valid
else:
    from nnue_bench import probe_momoku_weight, score_subset
    from oracle_audit import require_valid


def check_predictions(preds, n):
    for arm in ("base", "value", "policy", "both"):
        if len(preds[arm]) != n:
            raise ValueError(f"{arm}: missing rows")
    for i, (base, value, policy, both) in enumerate(zip(
            preds["base"], preds["value"], preds["policy"], preds["both"], strict=True)):
        for field in ("cp", "wdl"):
            if policy[field] != base[field] or value[field] != both[field]:
                raise ValueError(f"Unexpected {field} change at row {i}")
        if value["policy"] != base["policy"] or policy["policy"] != both["policy"]:
            raise ValueError(f"Unexpected policy change at row {i}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "base", "run", "oracle", "output"):
        p.add_argument("--"+key, type=Path, required=True)
    args = p.parse_args()
    from training.models.mix9.headcodec import Export, DW_BYTES, PREFIX

    paths = {"base": args.base}
    paths.update({k: args.run / (k+".bin.lz4") for k in ("value", "policy", "both")})
    models = {k: Export(v) for k, v in paths.items()}
    for arm, model in models.items():
        if model.body[:PREFIX+DW_BYTES] != models["base"].body[:PREFIX+DW_BYTES]:
            raise ValueError(f"{arm}: frozen features changed")
        for name, x in model.params.items():
            shared = arm == "both" or name.startswith(arm+"_")
            expected = models["both" if shared else "base"].params[name]
            if not (x == expected).all():
                raise ValueError(f"{arm}: unexpected tensor {name}")
    rows = [json.loads(s) for s in args.oracle.read_text(encoding="utf8").splitlines() if s.strip()]
    require_valid(rows)
    preds = {k: probe_momoku_weight(str(args.engine), str(path), rows) for k, path in paths.items()}
    check_predictions(preds, len(rows))
    result = {"n": len(rows), "sha256": {k: m.sha for k, m in models.items()}, "metrics": {}}
    for k in paths:
        metrics = score_subset(rows, preds[k])
        selected = {name: metrics[name] for name in ("wr_mse", "val_auc", "wld_kl_3class", "pol_top1", "pol_top3")}
        result["metrics"][k] = selected
        print(k, selected)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
