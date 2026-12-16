"""Training-only smooth policy weighting by the number of occupied squares."""
import torch
from utils.training_utils import cross_entropy_with_softlabel


@torch.no_grad()
def weights(board):
    if board.ndim != 4 or board.shape[1:] != (2, 15, 15):
        raise ValueError("Expected 15x15 binary side-to-move planes")
    stones = board.float().sum((1, 2, 3))
    raw = 1 + ((24-stones)/12).clamp(0, 1)
    return raw / raw.mean()


def opening_kl(logits, targets, board):
    losses = cross_entropy_with_softlabel(logits, targets, reduction="none", use_kl_divergence=True)
    return (losses * weights(board)).mean()
