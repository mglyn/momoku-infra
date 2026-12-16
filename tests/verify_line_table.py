"""Use the pinned trainer on PYTHONPATH to test dense vs table gradients."""

import sys
from pathlib import Path

import line_encoding_cpp
import numpy as np
import torch
from model.mixnet_components import Mapping

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.models.mix9.line_table import LineTable


def verify():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    table = LineTable("cpu", torch.float64)
    boards = torch.randint(3, (6, 15, 15))
    boards[0].zero_()
    boards[1].fill_(1)
    boards[2] = boards[3]
    planes = torch.stack((boards == 1, boards == 2), dim=1)
    codes = np.empty((len(boards), 4, 15, 15), dtype=np.int32)
    line_encoding_cpp.transform_boards_to_line_encoding(planes.numpy().astype(np.int8), codes, 11)
    for dirs in ([0, 1], [2, 3]):
        m = Mapping(2, 16, 8, fix_direction_order=True).double()
        # Nonzero bias exposes accidental reuse of on-board empty cells for padding.
        with torch.no_grad():
            for name, p in m.named_parameters():
                if "bias" in name:
                    p.uniform_(-0.2, 0.2)
        ref = m(planes.double(), dirs=dirs)
        got = table(m, torch.from_numpy(codes[:, dirs]))
        torch.testing.assert_close(ref, got, atol=1e-10, rtol=1e-10)
        upstream = torch.randn_like(ref)
        expected = torch.autograd.grad(ref, list(m.parameters()), upstream)
        observed = torch.autograd.grad(got, list(m.parameters()), upstream)
        for (name, _), a, b in zip(m.named_parameters(), expected, observed, strict=True):
            torch.testing.assert_close(a, b, atol=1e-8, rtol=1e-9, msg=name)
        print("PASS", dirs, len(expected), "gradient tensors, max absolute error",
              max((a-b).abs().max().item() for a, b in zip(expected, observed)))


if __name__ == "__main__":
    verify()
