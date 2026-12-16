"""GPU microbenchmark. Compare both mapping towers, including gather and backward."""

import argparse
import json
import statistics
from pathlib import Path

import line_encoding_cpp
import numpy as np
import torch
from model.mixnet import Mix9sNet
from utils.file_utils import load_torch_ckpt
from .line_reuse import sample_boards
from .line_table import LineTable


def run(args):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    net = Mix9sNet()
    state, _, _ = load_torch_ckpt(str(args.checkpoint))
    net.load_state_dict(state)
    net.cuda().train()
    boards, _ = sample_boards(args.data, np.random.default_rng(20261216), args.batch_size * 4)
    codes = np.empty((len(boards), 4, 15, 15), np.int32)
    line_encoding_cpp.transform_boards_to_line_encoding(boards, codes, 11, raw_code=False)
    batches = list(zip(torch.from_numpy(boards).cuda().float().split(args.batch_size),
                       torch.from_numpy(codes).cuda().split(args.batch_size)))
    grad = torch.randn((args.batch_size, 4, 64, 15, 15), device="cuda", dtype=torch.bfloat16)
    table = LineTable("cuda")

    def dense(x):
        return torch.cat([net.mapping1(x, dirs=[0, 1]), net.mapping2(x, dirs=[2, 3])], dim=1)

    compiled = torch.compile(dense, options=net.inductor_config, dynamic=False)

    def step(kind, i):
        x, enc = batches[i % len(batches)]
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if kind == "dense":
                return compiled(x)
            return torch.cat([table(net.mapping1, enc[:, :2]), table(net.mapping2, enc[:, 2:])], dim=1)

    def gradients():
        return torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])

    def error(a, b):
        return ((a.float()-b.float()).norm()/a.float().norm().clamp_min(1e-12)).item()

    baseline = step("dense", 0)
    baseline.backward(grad)
    dense_grad = gradients()
    alternative = step("table", 0)
    alternative.backward(grad)
    diff = {"output": error(baseline, alternative), "grad": error(dense_grad, gradients())}
    if not np.isfinite(list(diff.values())).all():
        raise RuntimeError("Nonfinite BF16 probe")
    del baseline, alternative, dense_grad

    times = {"table": [], "dense": []}
    for i in range(args.repeats + 8):
        for kind in (("table", "dense") if i % 2 else ("dense", "table")):
            a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            torch.compiler.cudagraph_mark_step_begin()
            a.record()
            output = step(kind, i)
            b.record()
            output.backward(grad)
            c.record()
            c.synchronize()
            if i >= 8:
                times[kind].append([a.elapsed_time(b), b.elapsed_time(c), a.elapsed_time(c)])
            del output
    return {"gpu": torch.cuda.get_device_name(), "batch_size": args.batch_size, "repeats": args.repeats,
            "relative_l2": diff, "median_ms": {k: dict(zip(("forward", "backward", "total"),
                map(statistics.median, zip(*v)))) for k, v in times.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.dumps(run(args), indent=2, allow_nan=False)
    print(report)
    args.output.write_text(report + "\n")
