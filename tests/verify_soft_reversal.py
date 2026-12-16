"""Run with the infra root and pinned trainer on PYTHONPATH."""
import numpy as np
import torch

from eval.mapping_probe import encode
from training.models.mix9.soft_reversal import pair_loss, reverse_ids


def main():
    boards = np.random.default_rng(20261216).integers(0, 3, (128, 15, 15), dtype=np.int8)
    reverse = reverse_ids(torch.device("cpu")).numpy()
    actual = reverse[encode(boards)]
    expected = encode(boards[:, ::-1, ::-1])[:, :, ::-1, ::-1]
    np.testing.assert_array_equal(actual, expected)
    codes = torch.tensor([0, 1, 2, 4], dtype=torch.int32)
    perm = torch.tensor([1, 0, 3, 2, 4], dtype=torch.int32)
    x = torch.tensor([[1.], [2.], [4.], [5.]], requires_grad=True)
    loss = pair_loss(codes, x, perm)
    torch.testing.assert_close(loss, torch.tensor(.4))
    loss.backward()
    torch.testing.assert_close(x.grad[:, 0], torch.tensor([-.8, .8, 0., 0.]))
    assert pair_loss(codes[2:], x[2:], perm).item() == 0
    print("PASS: line reversal, boundaries, paired gradient, missing and self pairs")


if __name__ == "__main__":
    main()
