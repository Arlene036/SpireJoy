"""Change the target only when two disjoint blocks beat the old favorite(s)."""

import numpy as np


def relax(p, old, blocks):
    p, y, x = (np.asarray(v, dtype=float) for v in (p, old, blocks))
    if (
        p.ndim != 1
        or len(p) < 2
        or y.shape != p.shape
        or x.shape != (2, len(p))
        or any(
            not np.isfinite(v).all() or v.min() < 0 or v.max() > 1.000001
            for v in (p, y, x)
        )
        or not np.isclose(p.sum(), 1)
        or not np.isclose(y.sum(), 1)
    ):
        raise ValueError("invalid distribution or unmatched outcomes")
    # All tied incumbent modes must be beaten. Order alone cannot decide.
    incumbent = x[:, p == p.max()].max(1, keepdims=True)
    advantage = (x - incumbent).min(0)
    w = np.where(advantage > 0.05 + 1e-12, advantage, 0.0)
    if not w.any():
        return y.copy()
    return 0.30 * y / y.sum() + 0.70 * w / w.sum()
