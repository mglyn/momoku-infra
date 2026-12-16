"""CPU-only Mix9s/Mix9sVQ mapping diagnostic before VQ, using trainer PYTHONPATH."""

import argparse
import json
import math
from pathlib import Path

import torch
import yaml

from mapping_probe import midgames
from model import build_model
from utils.file_utils import load_torch_ckpt


@torch.inference_mode()
def relative_rms(mapping, inputs, dirs):
    energy = error = 0.0
    for batch in inputs.split(16):
        both = torch.cat([batch, batch.flip((-2, -1))])
        a, b = mapping(both, dirs=dirs).clamp(-511/32, 511/32).chunk(2)
        b = b.flip((-2, -1))
        error += (a - b).square().sum().item()
        energy += 0.5 * (a.square().sum().item() + b.square().sum().item())
    if energy <= 0 or not math.isfinite(energy + error):
        raise ValueError("Degenerate or nonfinite features")
    return math.sqrt(error / energy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    board = torch.from_numpy(midgames(args.oracle))
    inputs = torch.stack([board == 1, board == 2], dim=1).float()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["model_type"] not in ("mix9s", "mix9svq") or cfg["model_args"]["input_type"] != "basicns":
        parser.error("Expected a Mix9s or Mix9sVQ basicns config")
    net = build_model(cfg["model_type"], **cfg["model_args"]).eval()
    checkpoints = sorted((Path(cfg["rundir"]) / "ckpts").glob(f"ckpt_ema*_{net.name}_*.pt"))
    if not checkpoints:
        parser.error("No matching EMA checkpoints")
    for path in checkpoints:
        state, _, _ = load_torch_ckpt(str(path))
        net.load_state_dict(state)
        print(json.dumps({
            "checkpoint": path.name, "positions": len(board),
            "pre_vq_orthogonal": relative_rms(net.mapping1, inputs, [0, 1]),
            "pre_vq_diagonal": relative_rms(net.mapping2, inputs, [2, 3]),
        }), flush=True)


if __name__ == "__main__":
    main()
