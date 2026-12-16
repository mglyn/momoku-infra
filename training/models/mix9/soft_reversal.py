"""Penalize disagreement on distinct observed reverse pairs, before VQ."""

from functools import lru_cache

import numpy as np
import torch


@lru_cache(maxsize=1)
def reverse_ids(device):
    from .line_table import codec, encode_lines

    table = np.full(codec.get_total_num_encoding(11), -1, dtype=np.int32)
    for width in range(1, 12):
        lines = (np.arange(3**width)[:, None] // 3**np.arange(width) % 3).astype(np.int8)
        codes = encode_lines(lines, 11)
        reverse = encode_lines(lines[:, ::-1].copy(), 11)
        for j in range(max(0, width-6), min(width, 6)):
            table[codes[:, j]] = reverse[:, width-1-j]
    flags = np.zeros(len(table), dtype=np.int8)
    codec.get_encoding_usage_flag(flags, 11)
    valid = np.flatnonzero(flags)
    if not np.array_equal(table >= 0, flags.astype(bool)) or not np.array_equal(
        table[table[valid]], valid
    ):
        raise RuntimeError("Invalid line reversal permutation")
    return torch.as_tensor(table, device=device)


def pair_loss(codes, features, reverse):
    """Codes must be sorted and unique. Ignore palindromes and missing partners."""
    partners = reverse[codes.long()]
    pos = torch.searchsorted(codes, partners).clamp_max(len(codes)-1)
    mask = ((codes[pos] == partners) & (codes < partners)).float()
    x = features.float()
    y = x[pos]
    error = ((x-y).square().sum(1)*mask).sum()
    energy = ((x.detach().square().sum(1)+y.detach().square().sum(1))*mask).sum()
    return 2*error / energy.clamp_min(1e-6)


def reversal_loss(codes, features):
    return pair_loss(codes, features, reverse_ids(codes.device))
