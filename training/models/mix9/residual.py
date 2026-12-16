"""Optional training-only Mix9 W/L/D KL weighting."""
import torch
from utils.training_utils import cross_entropy_with_softlabel


@torch.no_grad()
def residual_weights(logits, targets, scale):
    # Score = (1 + win - loss)/2. A draw contributes half a point.
    if not 0 <= scale <= 2:
        raise ValueError("Expected a scale in [0,2]")
    delta = logits.float().softmax(1) - targets.float()
    residual = (delta[:, 0] - delta[:, 1]).abs() * .5
    weight = 1 + scale * residual.clamp(max=.5)
    return weight / weight.mean()


def weighted_kl(logits, targets, scale):
    weights = residual_weights(logits, targets, scale)
    loss = cross_entropy_with_softlabel(logits, targets, reduction="none", use_kl_divergence=True)
    return (weights * loss).mean()
