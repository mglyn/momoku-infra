"""CPU parity test, followed by an isolated synthetic value-only gradient step."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from eval.mapping_probe import encode
from eval.stage_probe import boards
from training.models.mix9.fixed import FixedMix9
from training.models.mix9.headcodec import DW_BYTES, PREFIX, Export


def predict(net, code):
    probs = []
    with torch.no_grad():
        for c in code.split(32):
            o = net({"line_encoding": c})
            probs.append((o["value"].softmax(1)[:, [0, 2, 1]], o["policy"].flatten(1)))
    return [torch.cat(v) for v in zip(*probs)]


def check(source, rows, dest):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    net = FixedMix9(source, sha, heads="value")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "identity.bin.lz4"
        net.export(source, path)
        a, b = Export(source), Export(path)
        assert a.header == b.header and a.body == b.body
        print("PASS decoded byte identity", sha, flush=True)

    b = boards(rows)
    code = torch.from_numpy(encode(b).astype("int32"))
    net.eval()
    v, p = predict(net, code)
    occupied = torch.from_numpy(b.reshape(len(rows), 225) != 0)
    p = p.masked_fill(occupied, -torch.inf).softmax(1)
    np.savez_compressed(dest, wdl=v.numpy(), policy=p.numpy(),
                        ids=np.array([r["id"] for r in rows]), sha256=sha)
    print("PASS predictions", len(rows), flush=True)
    net.train()
    pred = net({"line_encoding": code[:8]})
    # No oracle targets are used. This throwaway file only tests the update path.
    pred["value"][:, 0].mean().backward()
    for k, param in net.named_parameters():
        if k.startswith("value_"):
            assert param.grad is not None and torch.isfinite(param.grad).all(), k
        else:
            assert param.grad is None, k
    torch.optim.SGD(net.parameters(), lr=.001).step()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "step.bin.lz4"
        net.export(source, path)
        new = Export(path)
        assert new.body != a.body and new.body[:PREFIX+DW_BYTES] == a.body[:PREFIX+DW_BYTES]
        for k, param in new.params.items():
            if not k.startswith("value_"):
                np.testing.assert_array_equal(a.params[k], param)
        rebuilt = FixedMix9(path, new.sha, heads="value").eval()
        v1, p1 = predict(net.eval(), code[:8])
        v2, p2 = predict(rebuilt, code[:8])
        torch.testing.assert_close(v1, v2, atol=1e-6, rtol=0)
        torch.testing.assert_close(p1, p2, atol=1e-6, rtol=0)
    print("PASS fixed features and policy, value-only update and reload")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weight", required=True, type=Path)
    p.add_argument("--oracle", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    check(args.weight, [json.loads(s) for s in args.oracle.read_text().splitlines() if s.strip()], args.output)
