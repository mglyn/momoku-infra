"""Run from infra with the patched trainer on PYTHONPATH."""
import torch
from training.models.mix9.opening import weights
from trainer.loss.supervised import compute_supervised_losses, compute_supervised_loss_statistics


def verify():
    b = torch.zeros(5, 2, 15, 15)
    for i, n in enumerate([0, 12, 18, 24, 58]):
        b[i, 0].view(-1)[:n:2] = 1
        b[i, 1].view(-1)[1:n:2] = 1
    w = torch.tensor([2., 2., 1.5, 1., 1.])
    w /= w.mean()
    torch.testing.assert_close(weights(b), w)
    torch.testing.assert_close(weights(b.flip((1, 2)).transpose(2, 3)), w)
    torch.manual_seed(123)
    p = torch.randn(5, 225, requires_grad=True)
    data = dict(board_input=b, policy_target=torch.randn(5, 225).softmax(1),
                value_target=torch.randn(5, 3).softmax(1))
    out = dict(value=torch.randn(5, 3, requires_grad=True), policy=p)
    base, cand = [compute_supervised_losses("KL+KL", data, out, opening_policy=x)[0]
                  for x in [False, True]]
    a, av = torch.autograd.grad(base, (p, out["value"]))
    c, cv = torch.autograd.grad(cand, (p, out["value"]))
    torch.testing.assert_close(c, a*w[:, None])
    torch.testing.assert_close(cv, av)
    x, y = [compute_supervised_loss_statistics("KL+KL", data, out, opening_policy=flag)
            for flag in [False, True]]
    assert repr(x) == repr(y)
    print("PASS: count, orientation, gradients, validation")


if __name__ == "__main__":
    verify()
