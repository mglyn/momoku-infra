"""CPU checks for training-only KL weighting on the pinned trainer."""
import torch
from training.models.mix9.residual import residual_weights, weighted_kl
from trainer.loss.supervised import compute_supervised_losses, compute_supervised_loss_statistics, value_loss_kl


def check():
    logits = torch.zeros(4, 3, requires_grad=True)
    y = torch.tensor([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.], [.5, 0., .5]])
    w = residual_weights(logits, y, 2.)
    assert not w.requires_grad
    expected = torch.tensor([1., 2., 2., 1.5])
    torch.testing.assert_close(w, expected / expected.mean())
    torch.testing.assert_close(residual_weights(logits, y[:, [1, 0, 2]], 2.), w)
    extreme = torch.tensor([[30., -30., 0.]]*2)
    torch.testing.assert_close(residual_weights(extreme, y[1:3], 2.), torch.tensor([2/3, 4/3]))
    torch.testing.assert_close(weighted_kl(logits, y, 0), value_loss_kl(logits, y))
    weighted_kl(logits, y, 2).backward()
    torch.testing.assert_close(logits.grad, (logits.detach().softmax(1)-y)*w[:, None]/4)
    data = dict(value_target=y, policy_target=torch.full((4, 225), 1./225))
    out = dict(value=logits, policy=torch.zeros(4, 1, 15, 15))
    results = []
    for scale in [0., 2.]:
        opts = dict(value_policy_ratio=4., score_residual_scale=scale)
        total, losses, _ = compute_supervised_losses("KL+KL", data, out, **opts)
        torch.testing.assert_close(losses["value_loss"], weighted_kl(logits, y, scale))
        torch.testing.assert_close(total, 1.6 * losses["value_loss"] + .4 * losses["policy_loss"])
        validation = compute_supervised_loss_statistics("KL+KL", data, out, **opts)
        results.append((losses, validation))
    assert results[0][0]["value_loss"] != results[1][0]["value_loss"]
    torch.testing.assert_close(results[0][0]["policy_loss"], results[1][0]["policy_loss"])
    assert repr(results[0][1]) == repr(results[1][1])
    print("PASS residual weights, W/L/D order, normalization, baseline and detached gradients")


if __name__ == "__main__":
    check()
