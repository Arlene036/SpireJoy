"""Outcome-consistent comparisons from two disjoint matched stream groups."""

import numpy as np
from torch.nn import functional as F

GAP = 0.05
MARGIN = 1.0
WEIGHT = {"draft": 0.10, "combat": 0.25}


def pairs(values):
    """One row per preferred/rejected option pair. No named or chosen-action input."""
    q = np.asarray(values, dtype=np.float64)
    if (
        q.ndim != 2
        or q.shape[0] != 4
        or q.shape[1] < 2
        or not np.isfinite(q).all()
        or q.min() < 0
        or q.max() > 1.000001
    ):
        raise ValueError("expected four matched outcome vectors")
    half = q.reshape(2, 2, -1).mean(1)
    agreed = (half[:, :, None] - half[:, None, :]).min(0) > GAP + 1e-12
    return np.argwhere(agreed)


def rank_loss(z, comparisons):
    """Average pairs within each menu. Empty menus contribute a zero term."""
    if z.ndim != 2 or len(z) != len(comparisons) or not len(z):
        raise ValueError("missing scores")
    ids = []
    for i, indices in enumerate(comparisons):
        if len(indices):
            ids.extend((i, int(a), int(b), 1 / len(indices)) for a, b in indices)
    if not ids:
        return z[:, 0].sum() * 0
    items, left, right, w = zip(*ids, strict=True)
    gap = z[items, left] - z[items, right]
    return (F.softplus(MARGIN - gap) * z.new_tensor(w)).sum() / len(z)
