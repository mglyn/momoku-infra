"""Check the fused operators and compare paired Mapping steps on one GPU."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics

import line_encoding_cpp as codec
import numpy as np
import torch
from model.mixnet import Mix9sNet
from .fused_lines import gather_rows
from .line_table import LineTable
from .line_reuse import sample_boards


def check_ops():
    for channels in (64, 128):
        for dtype in (torch.float32, torch.bfloat16):
            for ix in (torch.int32, torch.int64):
                x = torch.randn(101, channels, device="cuda", dtype=dtype, requires_grad=True)
                ids = torch.randint(102, (113, 3), device=x.device, dtype=ix)
                ids[:20] = 0
                ids[-1] = 101
                y = gather_rows(x, ids)
                ref = torch.nn.functional.pad(x.float(), (0, 0, 0, 1))[ids.flatten()].to(dtype)
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
                grad = torch.randn(channels, len(y), device=x.device, dtype=dtype).T
                grads = [torch.autograd.grad(v, x, grad)[0] for v in (ref, y)]
                torch.testing.assert_close(*grads, atol=1e-5, rtol=1e-5)


def run(args):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    check_ops()
    print("PASS: padding, duplicates, non-contiguous gradients and tails", flush=True)
    net = Mix9sNet()
    net.load_state_dict(torch.load(args.ema, weights_only=True, map_location="cpu")["model"])
    net.cuda()
    tables = [LineTable("cuda", fused=False, graph=False),
              LineTable("cuda", fused=args.fused, graph=args.graph)]
    boards, _ = sample_boards(args.data, np.random.default_rng(20261216), 4096)
    codes = np.empty((4096, 4, 15, 15), dtype=np.int32)
    codec.transform_boards_to_line_encoding(boards, codes, 11, raw_code=False)
    batches = torch.from_numpy(codes).cuda().chunk(4)
    grad = torch.randn(1024, 4, 64, 15, 15, device="cuda", dtype=torch.bfloat16)

    def forward(table, batch):
        net.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat((table(net.mapping1, batch[:, :2]), table(net.mapping2, batch[:, 2:])), 1)

    errors = []
    for i, batch in enumerate(batches):
        if i == 2 and args.graph:
            # Check that replay observes in-place optimizer changes.
            with torch.no_grad():
                net.mapping1.final_conv.bias.add_(0.05)
        results = []
        for table in tables:
            y = forward(table, batch)
            y.backward(grad)
            g = torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None])
            results.append((y.detach(), g))
            del y  # Do not retain baseline AccumulateGrad on the default CUDA stream.
        (a, ga), (b, gb) = results
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        errors.append(float((ga-gb).norm()/ga.norm()))
        if not np.isfinite(errors[-1]) or errors[-1] > 0.005:
            raise ValueError(f"Gradient mismatch: {errors}")
    if args.graph and len(tables[1].graphs) != 2:
        raise RuntimeError("Both towers must exercise CUDA graph replay")
    samples = [[], []]
    for i in range(40):
        for k in ((0, 1) if i % 2 == 0 else (1, 0)):
            start, mid, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            start.record()
            y = forward(tables[k], batches[i % 4])
            mid.record()
            y.backward(grad)
            end.record()
            end.synchronize()
            if i >= 8:
                samples[k].append([start.elapsed_time(mid), mid.elapsed_time(end), start.elapsed_time(end)])
            del y
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), batch_size=1024,
                  fused=args.fused, graph=args.graph,
                  ema_sha256=hashlib.sha256(args.ema.read_bytes()).hexdigest(),
                  codes_sha256=hashlib.sha256(codes.tobytes()).hexdigest(),
                  grad_sha256=hashlib.sha256(grad.view(torch.int16).cpu().numpy().tobytes()).hexdigest(),
                  forward_exact=True, grad_rel_l2=errors, repeats=len(samples[0]))
    for name, series in zip(("baseline_ms", "candidate_ms"), samples):
        report[name] = dict(zip(("fwd", "bwd", "total"), map(statistics.median, zip(*series))))
    print(json.dumps(report, indent=2))
    report["pairs"] = list(zip(*samples))
    args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--ema", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--fused", action=argparse.BooleanOptionalAction, default=True)
    run(parser.parse_args())
