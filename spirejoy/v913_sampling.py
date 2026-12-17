"""Torch implementation of the frozen tail4_all behavior, on legal actions only."""

import torch


def tail_logits(raw):
    # Centering preserves the probabilities of ordinary warmed logits before compression.
    valid = torch.isfinite(raw)
    warm = raw * 0.25
    gap = (warm.max(dim=1, keepdim=True).values - warm).masked_fill(~valid, 0)
    mapped = torch.where(gap <= 2, -gap, -2 - torch.log1p((gap - 2).clamp_min(0)))
    return mapped.masked_fill(~valid, -torch.inf)


def local_derivative(raw):
    """Diagonal of d log p / d raw, for the post-fit advantage audit only."""
    best, idx = raw.max(dim=1, keepdim=True)
    gap = (best - raw) * 0.25
    slope = 0.25 / (1 + (gap - 2).clamp_min(0))
    p = tail_logits(raw).softmax(-1)
    # Changing the top score changes the gap to every other action.
    others = (p * slope).scatter(1, idx, 0).sum(1, keepdim=True)
    return ((1 - p) * slope).scatter(1, idx, others)
