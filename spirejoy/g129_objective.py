"""Policy targets from matched, post-action battle results. No card IDs."""

import numpy as np


def score(ys):
    y = np.asarray(ys, dtype=np.float64)
    if y.ndim != 3 or y.shape[0] != 6 or y.shape[1] < 2 or y.shape[2] != 8:
        raise ValueError("expected six complete streams")
    if not np.isfinite(y).all() or y.min() < 0 or y.max() > 1.000001:
        raise ValueError("invalid outcome")
    return y[:, :, :6].reshape(6, y.shape[1], 2, 3) @ np.array([0.3, 0.4, 0.3])


def calibrate(menus):
    # Equal weight for each menu. Separate scales by role, tower and objective.
    var = [q.mean(0).var(0) for q in menus]
    if not var:
        raise ValueError("no calibration sample")
    return np.maximum(0.02, np.sqrt(np.mean(var, axis=0)))


def distribution(values, prob, scale):
    """Return anchored and two-fold supported targets, plus the new mixture weight."""
    q = np.asarray(values, dtype=np.float64)
    p = np.asarray(prob, dtype=np.float64)
    if (
        p.ndim != 1
        or len(p) < 2
        or (p < 0).any()
        or not np.isclose(p.sum(), 1)
        or not np.isfinite(q).all()
        or q.shape not in ((6, len(p)), (4, len(p)))
        or not np.isfinite(scale)
        or scale <= 0
    ):
        raise ValueError("wrong action support or scale")
    p = p / p.sum()
    halves = q.reshape(2, -1, len(p)).mean(axis=1)
    z = np.clip((halves - halves.mean(1, keepdims=True)) / scale, -3, 3)
    raw = np.exp(z) * p
    anchored = 0.2 * p + 0.8 * (raw / raw.sum(1, keepdims=True)).mean(0)
    # An alternative must beat the original mixture in BOTH disjoint groups.
    worst = (halves - (halves @ p)[:, None]).min(0)
    support = np.clip(worst / scale - 0.1, 0, 2)
    weight = float(0.5 * min(support.max(), 1.0))
    if weight == 0:
        return anchored, anchored.copy(), 0.0
    return anchored, (1 - weight) * anchored + weight * support / support.sum(), weight


def targets(q, p, scales):
    a, j, _ = distribution(q[:, :, 1], p, scales[1])
    _, s, _ = distribution(q[:, :, 0], p, scales[0])
    return {"anchored": a, "survival": s, "joint": j}


def reproducibility(q, p):
    """Cross-fitted estimates. Never select a winner on its evaluation streams."""
    q = np.asarray(q, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if (
        q.shape != (6, len(p))
        or not np.isfinite(q).all()
        or not np.isclose(p.sum(), 1)
        or p.ndim != 1
        or (p < 0).any()
    ):
        raise ValueError("expected six streams per menu")
    p = p / p.sum()
    h = q.reshape(2, 3, len(p)).mean(axis=1)
    residual = h - (h @ p)[:, None]
    # Uniform tie break, including ties where all alternatives failed.
    chosen = (h.max(axis=1, keepdims=True) - h) < 1e-8
    selector = chosen / chosen.sum(axis=1, keepdims=True)
    centered = h - h.mean(axis=1, keepdims=True)
    return {
        "fitted_gain": float(np.mean((selector * residual).sum(1))),
        "other_gain": float(np.mean((selector * residual[::-1]).sum(1))),
        "agreement": float(selector[0] @ selector[1]),
        "tail_share": float(selector[:, p < 0.01].sum(1).mean()),
        "tail_contribution": float(
            np.mean((selector[:, p < 0.01] * residual[::-1, p < 0.01]).sum(1))
        ),
        "signal": float((centered[0] * centered[1]).mean()),
        "total": float(np.mean(centered**2)),
    }
