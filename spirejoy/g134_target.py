"""Cross-fitted backup for a two-step legal action. No card or hero names."""

import numpy as np

from g129_objective import distribution

CAP = 0.12
REPS = 4


def returns(values, pulse=False):
    """First six fields describe progress and utility, last field is battle J."""
    x = np.asarray(values, dtype=np.float64)
    if (
        x.ndim != 3
        or x.shape[0] != REPS
        or x.shape[1] < 2
        or x.shape[2] != 9
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1.000001
    ):
        raise ValueError("incomplete rollout")
    q = x[:, :, 3:6] @ np.array([0.30, 0.40, 0.30])
    return 0.75 * q + 0.25 * x[:, :, 8] if pulse else q


def move(p, y, cap=CAP):
    """Bound total variation without reducing a rare action to a multiple of its prior."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if (
        p.ndim != 1
        or p.shape != y.shape
        or not 0 <= cap <= 1
        or any(v.min() < 0 or not np.isclose(v.sum(), 1) for v in (p, y))
    ):
        raise ValueError("invalid distributions")
    p = p / p.sum()
    y = y / y.sum()
    return p + min(1.0, cap / max(0.5 * np.abs(y - p).sum(), 1e-12)) * (y - p)


def target(q, p, scale):
    return move(p, distribution(q, p, scale)[1])


def backup(values, prob, scale, improve):
    """Choose on the opposite two streams. Do not maximize evaluation noise."""
    v = np.asarray(values, dtype=np.float64)
    p = np.asarray(prob, dtype=np.float64)
    if (
        v.shape != (REPS, len(p))
        or not np.isfinite(v).all()
        or not scale > 0
        or not np.isclose(p.sum(), 1)
        or p.min() < 0
    ):
        raise ValueError("unpaired child")
    p = p / p.sum()
    if not improve:
        return v @ p
    out = np.empty(REPS)
    for use, test in ((v[:2], slice(2, 4)), (v[2:], slice(0, 2))):
        # Apply the same two-group rule, one independent observation in each group.
        y = target(np.repeat(use, 2, axis=0), p, scale)
        out[test] = v[test] @ y
    return out


def policy_value(q, p, children):
    """Marginalize conditional continuations before weighting the parent."""
    v = np.asarray(q, dtype=np.float64).copy()
    for a, (y, r) in children.items():
        v[:, a] = np.asarray(y) @ r
    return float(v.mean(0) @ p)
