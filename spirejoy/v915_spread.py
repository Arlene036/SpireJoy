"""Menu-wise reference scale for autonomous post-fork reward PPO only."""

import torch


def centered(scores, valid):
    n = valid.sum(1, keepdim=True)
    safe = scores.masked_fill(~valid, 0)
    z = (safe - safe.sum(1, keepdim=True) / n).masked_fill(~valid, 0)
    return z, 1 + z.square().sum(1, keepdim=True) / n


def reward_shift(scores, old):
    """Return deviations from the behavior logits at the original spread.

    The denominator stays differentiable. A floor of one avoids singularities
    near ties. Only real actions enter the per-menu mean and variance.
    """
    valid = torch.isfinite(old)
    if not torch.equal(valid, torch.isfinite(scores)) or not valid.any(1).all():
        raise ValueError("inconsistent legal menu")
    ref, base = centered(old.detach(), valid)
    current, live = centered(scores, valid)
    return current * (base / live).sqrt() - ref


def local_slope(old, p):
    """Diagonal d log(p_i) / d z_i at rollout scores, before clipping."""
    valid = torch.isfinite(old)
    x, den = centered(old, valid)
    mean = (x * p).sum(1, keepdim=True)
    correction = x * (x - mean) / (den * valid.sum(1, keepdim=True))
    return ((1 - p - correction) / 4).masked_fill(~valid, 0)
