"""Prepare, run or export a fixed-feature Mix9 trial with the pinned trainer."""
import argparse
import hashlib
from pathlib import Path
import runpy
import sys

import torch
import yaml

from training.models.mix9.fixed import FixedMix9
from training.models.mix9.headcodec import Export
from training.scripts.b1024 import config
from utils.file_utils import load_torch_ckpt


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(data, source, out, steps, heads):
    cfg = config(data, out, 1, False)
    if steps < 256 or steps % 256:
        raise ValueError("Use a positive multiple of 256 steps")
    for d in cfg["train_datas"] + cfg["val_datas"]:
        if not any(Path(d).glob("*.npz")):
            raise ValueError(d)
    cfg.update(model_type="mix9_fixed", model_args=dict(source=str(source), sha256=sha(source), heads=heads),
               rundir=str(out/"heads"), iterations=steps, learning_rate=.0001, ema_decay=.998,
               log_interval=256, show_interval=256, save_interval=steps,
               temp_save_interval=steps, val_interval=steps, random_seed=20261216)
    cfg["data_pipeline"]["advanced"]["decoded_cache_bytes"] = "9GiB"
    FixedMix9(**cfg["model_args"])
    out.mkdir(parents=True, exist_ok=False)
    (out/"trial.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")


def export(out):
    cfg = yaml.safe_load((out/"trial.yaml").read_text(encoding="utf8"))
    model = FixedMix9(**cfg["model_args"]).eval()
    ckpt = f"ckpt_ema{cfg['ema_decay']}_{model.name}_{cfg['iterations']:07d}.pt"
    path = out / "heads" / "ckpts" / ckpt
    state, _, meta = load_torch_ckpt(str(path))
    if int(meta["iteration"]) != cfg["iterations"] or float(meta["ema_decay"]) != cfg["ema_decay"]:
        raise ValueError("Not the final EMA")
    model.load_state_dict(state, strict=True)
    source = Path(cfg["model_args"]["source"])
    base = Export(source)
    if base.sha != model.source_sha:
        raise ValueError("Source file changed")
    variants = ("value", "policy", "both") if model.heads == "both" else (model.heads,)
    for part in variants:
        dest = out / (part+".bin.lz4")
        params = dict(base.params)
        for k, param in model.named_parameters():
            if param.requires_grad and (part == "both" or k.startswith(part+"_")):
                params[k] = param.detach().cpu().numpy()
        base.save(params, dest)
        loaded = Export(dest)
        changed = {k for k, v in loaded.params.items() if not (v == base.params[k]).all()}
        if not changed or any(k.startswith("feature_") or
                              (part != "both" and not k.startswith(part+"_")) for k in changed):
            raise ValueError(f"Unexpected changed fields in {part}: {changed}")
        print(part, "changed", len(changed), "parameter tensors", flush=True)
    files = [out / (part+".bin.lz4") for part in variants]
    (out/"weights.sha256").write_text("".join(f"{sha(f)}  {f.name}\n" for f in files))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("prepare", "train", "export"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--data", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--steps", type=int, default=4096)
    p.add_argument("--heads", choices=("both", "policy", "value"), default="both")
    args = p.parse_args()
    out = args.out.resolve()
    if args.action == "prepare":
        if not args.data or not args.source:
            p.error("Preparation requires --data and --source")
        prepare(args.data.resolve(), args.source.resolve(), out, args.steps, args.heads)
    elif args.action == "train":
        # Running in the trainer checkout preserves its usual import paths.
        sys.argv = ["train.py", "-c", str(out / "trial.yaml")]
        runpy.run_path("train.py", run_name="__main__")
    else:
        export(out)
