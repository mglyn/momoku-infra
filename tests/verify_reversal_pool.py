"""Run with the patched trainer on PYTHONPATH. CPU only, no datasets needed."""

import torch
from model.mixnet import Mix9sNet
from model.mixnet_vq import Mix9sVQNet


def check_mapping(m, original, board, dirs):
    # A 180 degree rotation reverses all four lines without permuting directions.
    flip = lambda x: x.flip((-2, -1))
    y = m(board, dirs=dirs)
    ref = (original(board, dirs=dirs) + flip(original(flip(board), dirs=dirs))) / 2
    torch.testing.assert_close(y, ref)
    y.square().mean().backward()
    for p in (m.gap, m.d_conv.weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    with torch.no_grad():
        m.gap.normal_(std=0.1)
        y = m(board, dirs=dirs)
        assert not torch.allclose(y, ref)
        torch.testing.assert_close(y, flip(m(flip(board), dirs=dirs)))
        # A line exported in an independent row must agree with its board feature.
        for k, direction in enumerate(dirs):
            for i, j in ((0, 0), (1, 13), (7, 7), (14, 0), (14, 14)):
                di, dj = ((0, 1), (1, 0), (1, -1), (1, 1))[direction]
                points = [(i + d*di, j + d*dj) for d in range(-5, 6)
                          if 0 <= i + d*di < 15 and 0 <= j + d*dj < 15]
                line = torch.stack([board[:, :, r, c] for r, c in points], dim=-1)
                packed = line.transpose(0, 1).unsqueeze(0)
                export = m(packed, dirs=[0])[0, 0, :, :, points.index((i, j))].T
                torch.testing.assert_close(export, y[:, k, :, i, j], atol=2e-5, rtol=1e-5)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(42)
    original = Mix9sNet()
    net = Mix9sNet(reversal_pool=True)
    missing, unexpected = net.load_state_dict(original.state_dict(), strict=False)
    assert set(missing) == {"mapping1.gap", "mapping2.gap"} and not unexpected
    board = torch.nn.functional.one_hot(torch.randint(3, (3, 15, 15)), 3)[..., 1:]
    board = board.permute(0, 3, 1, 2).float()
    check_mapping(net.mapping1, original.mapping1, board, [0, 1])
    check_mapping(net.mapping2, original.mapping2, board, [2, 3])
    vq = Mix9sVQNet(reversal_pool=True, codebook_size=256)
    missing, unexpected = vq.load_state_dict(net.state_dict(), strict=False)
    assert all(k.startswith("vq_layers.") for k in missing) and not unexpected
    torch.testing.assert_close(vq.mapping1.gap, net.mapping1.gap)
    torch.testing.assert_close(vq.mapping2.gap, net.mapping2.gap)
    print("PASS: mean initialization, gradients, reversal, board vs export, VQ transfer")
