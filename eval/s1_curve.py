"""Compare dense Mix9s EMA checkpoints on fixed external positions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .stage_probe import boards, square
    from .oracle_audit import require_valid
else:
    from stage_probe import boards, square
    from oracle_audit import require_valid


def metrics(rows, wdl, policy):
    if wdl.shape != (len(rows), 3) or policy.shape != (len(rows), 225):
        raise ValueError("Prediction shape mismatch")
    for a in (wdl, policy):
        if not np.isfinite(a).all() or a.min() < 0 or not np.allclose(a.sum(1), 1., atol=1e-5):
            raise ValueError("Invalid probabilities")
    y = np.array([r["oracle_wdl_stm"] for r in rows])
    target = y @ [1, .5, 0]
    score = wdl @ [1, .5, 0]
    err = (score-target)**2
    best = np.array([square(r["oracle_mcts_policy"][0][0]) for r in rows])
    hit = np.argsort(-policy, axis=1, kind="stable")[:, :3] == best[:, None]
    result = {}
    for group in ["all"]+sorted({r["bucket"] for r in rows}):
        mask = np.array([group == "all" or r["bucket"] == group for r in rows])
        result[group] = dict(n=int(mask.sum()), mse=float(err[mask].mean()),
            draw_bias=float((wdl[mask, 1]-y[mask, 1]).mean()),
            top1=hit[mask, 0].mean(), top3=hit[mask].any(1).mean())
    return result


def main():
    import torch
    import yaml
    from model import build_model
    from utils.file_utils import load_torch_ckpt

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--oracle", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    cfg = yaml.safe_load((args.run / "stage1.yaml").read_text())
    if cfg["model_type"] != "mix9s" or cfg["model_args"]["input_type"] != "basicns":
        raise ValueError("Expected an unmodified basicns Mix9s model")
    model = build_model("mix9s", **cfg["model_args"]).eval()
    files = sorted((args.run / "mix9s/ckpts").glob(f"ckpt_ema{cfg['ema_decay']}_{model.name}_*.pt"))
    if not files:
        p.error("No matching EMA checkpoints")
    sets = {}
    for path in args.oracle:
        rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line.strip()]
        require_valid(rows)
        b = boards(rows)
        if path.stem in sets:
            p.error("Oracle names must be unique")
        sets[path.stem] = (rows, torch.from_numpy(np.stack([b == 1, b == 2], 1)).float())
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.no_grad(), (args.output/"curve.jsonl").open("w", encoding="utf8") as f:
        for path in files:
            state, _, meta = load_torch_ckpt(str(path))
            model.load_state_dict(state)
            step = int(meta["iteration"])
            if step != int(path.stem.split("_")[-1]):
                raise ValueError("Unexpected checkpoint iteration")
            record = dict(step=step, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            for name, (rows, inputs) in sets.items():
                vs, ps = [], []
                for batch in inputs.split(32):
                    out = model(dict(board_input=batch, stm_input=batch.new_zeros(len(batch), 1)))
                    vs.append(out["value"].softmax(-1)[:, [0, 2, 1]].numpy())
                    logits = out["policy"].reshape(len(batch), 225)
                    logits.masked_fill_(batch.sum(1).reshape_as(logits).bool(), -torch.inf)
                    ps.append(logits.softmax(-1).numpy())
                wdl, pol = np.concatenate(vs), np.concatenate(ps)
                record[name] = metrics(rows, wdl, pol)
                np.savez_compressed(args.output/f"{name}-{step}.npz", wdl=wdl, policy=pol,
                    ids=np.array([r["id"] for r in rows]))
                print(step, name, record[name]["all"], flush=True)
            f.write(json.dumps(record, allow_nan=False)+"\n")
            f.flush()


if __name__ == "__main__":
    main()
