"""All-option draft targets and paired combat advantages from simulator outcomes only."""

import numpy as np

from g127_return import per_stream


def component(y):
    q = per_stream(y)
    v = np.array(y, dtype=float)[:, :, [0, 3]]
    return q, v


def draft_target(scores, p, scale):
    """Average leave-one-out targets. Never interpret sampled action IDs as labels."""
    q = np.asarray(scores, dtype=float)
    p = np.asarray(p, dtype=float)
    if (
        q.shape != (3, len(p))
        or not np.isfinite(q).all()
        or not np.isclose(p.sum(), 1, atol=1e-5)
        or (p < 0).any()
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("invalid draft support")
    p = p / p.sum()
    held = (q.sum(axis=0) - q) / 2
    z = np.clip((held - held.mean(axis=1, keepdims=True)) / scale, -3, 3)
    target = p * np.exp(z)
    target = target / target.sum(axis=1, keepdims=True)
    return 0.2 * p + 0.8 * target.mean(0)


def advantages(v):
    """Baseline uses only the other two streams of the same option."""
    v = np.array(v, dtype=np.float64)
    if v.ndim != 3 or v.shape[0] != 3 or v.shape[2] != 2 or not np.isfinite(v).all():
        raise ValueError("expected three matched streams")
    return 1.5 * (v - v.mean(0))


def scales(grids):
    """One vote per opening when calibrating each signal's RMS."""
    levels = []
    for grid in grids:
        q, v = component(grid)
        levels.append([q.mean(0).var(axis=0), np.mean(advantages(v) ** 2, axis=(0, 1))])
    if not levels:
        raise ValueError("no openings")
    rms = np.sqrt(np.mean(levels, axis=0))
    if not (rms > 1e-8).all():
        raise ValueError("degenerate credit")
    return rms
