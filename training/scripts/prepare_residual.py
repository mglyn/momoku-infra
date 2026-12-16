"""Make matched control and residual trials from one final Mix9sVQ EMA."""
import argparse
import hashlib
from pathlib import Path

import torch
import yaml
from model import build_model
from utils.file_utils import load_torch_ckpt
from training.scripts.b1024 import config


def prepare(data, ema, out, seed):
    state, _, metadata = load_torch_ckpt(str(ema))
    if "ema_decay" not in metadata:
        raise ValueError("Expected an EMA with iteration metadata")
    print("Initial EMA", hashlib.sha256(ema.read_bytes()).hexdigest(), metadata)
    configs = {}
    for arm, scale in (("control", 0.0), ("residual", 2.0)):
        cfg = config(data, out / arm, 2, False)
        cfg.update(load_from=str(ema), iterations=4096, log_interval=256, show_interval=256,
                   learning_rate=0.0001, ema_decay=0.998, val_interval=4096, save_interval=4096,
                   temp_save_interval=4096, random_seed=seed)
        cfg["model_args"]["accelerated_search"] = False
        cfg["loss_args"]["score_residual_scale"] = scale
        configs[arm] = cfg
    for d in cfg["train_datas"] + cfg["val_datas"]:
        if not any(Path(d).glob("*.npz")):
            raise FileNotFoundError(d)
    model = build_model(cfg["model_type"], **cfg["model_args"])
    model.load_state_dict(state, strict=True)
    init = [v for k,v in state.items() if k.endswith(".inited")]
    if len(init) != 2 or not all(bool(x.item()) for x in init):
        raise ValueError("Both codebooks must be initialized")
    if not all(torch.isfinite(x).all() for x in state.values()):
        raise ValueError("Nonfinite checkpoint")
    out.mkdir(parents=True, exist_ok=False)
    for arm, cfg in configs.items():
        (out / arm).mkdir()
        (out / arm / "stage2.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        filename = f"ckpt_ema{cfg['ema_decay']}_{model.name}_{cfg['iterations']:07d}.pt"
        (out / arm / "ema-name").write_text(filename)
    print("Verified both codebooks and initialized pair in", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--ema", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=20261216)
    args = p.parse_args()
    prepare(args.data.resolve(), args.ema.resolve(), args.out.resolve(), args.seed)
