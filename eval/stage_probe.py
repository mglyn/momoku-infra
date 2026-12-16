"""Compare Mix9 EMA, VQ, exported tables and the engine on identical positions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

if __package__:
    from .mapping_probe import encode, read_tables
    from .nnue_bench import probe_momoku_weight
else:
    from mapping_probe import encode, read_tables
    from nnue_bench import probe_momoku_weight


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def boards(rows):
    out = np.zeros((len(rows), 15, 15), dtype=np.int8)
    for board, row in zip(out, rows):
        n = len(row["moves"])
        for ply, move in enumerate(row["moves"]):
            x, y = map(int, move.split(","))
            if not (0 <= x < 15 and 0 <= y < 15) or board[y, x]:
                raise ValueError(f"Illegal move {move}")
            board[y, x] = 1 + ((ply ^ n) & 1)
    return out


def predict(args, rows):
    import torch
    import yaml
    from model import build_model
    from utils.file_utils import load_torch_ckpt

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    book, ids = read_tables(args.weight)
    book = torch.tensor(book, device=args.device).float() / 32
    ids = torch.tensor(ids.astype(np.int64), device=args.device)
    b = boards(rows)
    planes = torch.tensor(np.stack([b == 1, b == 2], 1), device=args.device).float()
    lines = torch.tensor(encode(b), device=args.device, dtype=torch.int32)
    data = dict(oracle=digest(args.oracle), weight=digest(args.weight))

    def lookup(feature, batch):
        code = batch["line_encoding"].long()
        v = [book[i][ids[i][code[:, 2*i:2*i+2]]] for i in range(2)]
        return torch.cat(v, 1).permute(0, 1, 4, 2, 3), {}, {}

    @torch.no_grad()
    def run(net, label):
        values, policies = [], []
        for i in range(0, len(b), args.batch):
            inp = planes[i:i+args.batch]
            out = net(dict(board_input=inp, line_encoding=lines[i:i+args.batch],
                           stm_input=inp.new_zeros(len(inp), 1)))
            # Trainer logits are W,L,D. Oracle and Momoku UCI report W,D,L.
            values.append(out["value"].softmax(-1)[:, [0, 2, 1]].cpu())
            p = out["policy"].reshape(len(inp), 225)
            p = p.masked_fill(inp.sum(1).reshape_as(p).bool(), -torch.inf)
            policies.append(p.argsort(dim=1, descending=True)[:, :3].cpu())
        data[label + "_wdl"] = torch.cat(values).numpy()
        data[label + "_top"] = torch.cat(policies).numpy()
        print(label, "done", flush=True)

    for i, kind in enumerate(("mix9s", "mix9svq"), 1):
        cfg = yaml.safe_load((args.run / f"stage{i}.yaml").read_text())
        if cfg["model_type"] != kind or cfg["model_args"]["input_type"] != "basicns":
            raise ValueError("Require Mix9s then Mix9sVQ with basicns")
        net = build_model(kind, **cfg["model_args"])
        filename = f"ckpt_ema{cfg['ema_decay']}_{net.name}_{cfg['iterations']:07d}.pt"
        ckpt = args.run / kind / "ckpts" / filename
        data[kind] = ckpt.name
        data[kind + "_sha256"] = digest(ckpt)
        state, _, _ = load_torch_ckpt(str(ckpt))
        net.load_state_dict(state)
        net.eval().to(args.device)
        if i == 1:
            run(net, "s1")
        else:
            run(net, "vq")
            net.do_feature_quantization = lambda feature, batch: (feature, {}, {})
            run(net, "bypass")
            net.do_feature_quantization = lookup
            run(net, "table")
    np.savez_compressed(args.cache, **data)


def square(move):
    x, y = map(int, move.split(","))
    return 15*y + x


def compare(args, rows):
    with np.load(args.cache) as archive:
        data = dict(archive)
    if str(data["oracle"]) != digest(args.oracle) or str(data["weight"]) != digest(args.weight):
        raise ValueError("Mismatched reference positions or exported weight")
    preds = probe_momoku_weight(str(args.engine), str(args.weight), rows)
    data["engine_wdl"] = np.array([p["wdl"] for p in preds])
    data["engine_top"] = np.array([[square(s) for s, _ in p["policy"][:3]] for p in preds])
    target = np.array([r["oracle_wdl_stm"] for r in rows]) @ [1, .5, 0]
    best = np.array([square(r["oracle_mcts_policy"][0][0]) for r in rows])
    report = {k: str(v) for k, v in data.items() if v.ndim == 0}
    for group in ["all"] + sorted({r["bucket"] for r in rows}):
        idx = np.array([group == "all" or r["bucket"] == group for r in rows])
        result = {"n": int(idx.sum())}
        scores = {}
        for name in ["s1", "bypass", "vq", "table", "engine"]:
            wdl = data[name + "_wdl"][idx]
            if not np.allclose(wdl.sum(1), 1, atol=.002):
                raise ValueError(name)
            s = scores[name] = wdl @ [1, .5, 0]
            hit = data[name + "_top"][idx] == best[idx, None]
            result[name] = dict(mse=np.mean((s-target[idx])**2), top1=hit[:, 0].mean(),
                                top3=hit.any(1).mean())
        for a, b in [("bypass", "vq"), ("vq", "table"), ("table", "engine"), ("vq", "engine")]:
            err = np.abs(scores[a]-scores[b])
            result[a+"_"+b] = dict(mae=err.mean(), max=err.max(), p95=np.quantile(err, .95),
                move_agreement=(data[a+"_top"][idx, 0] == data[b+"_top"][idx, 0]).mean())
        report[group] = result
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report["all"], indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--weight", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--run", type=Path, help="Generate predictions using trainer PYTHONPATH")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="cuda")
    p.add_argument("--engine", type=Path, help="Compare cached predictions with this engine")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    rows = [json.loads(s) for s in args.oracle.read_text(encoding="utf8").splitlines() if s.strip()]
    if args.run:
        predict(args, rows)
    if args.engine and args.output:
        compare(args, rows)
    elif not args.run or args.engine or args.output:
        p.error("Provide --run and/or both --engine and --output")
