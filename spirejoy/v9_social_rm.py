"""Offline pairwise outcome scorer. No raw audience data, actor or PPO connector."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

# Fractions from comparable, complete encounters. Missing evidence is not zero.
FIELDS = (
    "opening_progress",
    "peak_progress",
    "late_progress",
    "repeat_progress",
    "extra_draw_used",
    "discard_return",
    "energy_reused",
    "linked_progress",
)


def vector(outcome: Mapping[str, float]):
    if set(outcome) != set(FIELDS):
        raise ValueError("Expected only a complete, anonymous encounter summary")
    x = np.asarray([outcome[k] for k in FIELDS], dtype=float)
    if x.shape != (len(FIELDS),) or not np.all((x >= 0) & (x <= 1)):
        raise ValueError("Expected one finite fraction per field")
    return x


@dataclass(frozen=True)
class Contrast:
    left: Mapping[str, float]
    right: Mapping[str, float]
    p_left: float  # strength of preference conditional on a comparison
    confidence: float  # reliability of alignment and evidence
    group: str  # local episode key, used only to cap sample influence


@dataclass(frozen=True)
class Ranker:
    weights: tuple[float, ...]

    def compare(self, left, right):
        return float(expit((vector(left) - vector(right)) @ self.weights))


def fit(pairs, *, l2=0.05):
    """Weighted Bradley–Terry likelihood with a linear utility and no intercept."""
    if not np.isfinite(l2) or l2 <= 0:
        raise ValueError("Expected positive finite regularization")
    x, y, w = [], [], []
    totals = {}
    groups = []
    for pair in pairs:
        if not (0 <= pair.p_left <= 1 and 0 < pair.confidence <= 1 and pair.group):
            raise ValueError("Omit unaligned or uncertain pairs without evidence")
        x.append(vector(pair.left) - vector(pair.right))
        y.append(pair.p_left)
        w.append(pair.confidence)
        groups.append(pair.group)
        totals[pair.group] = totals.get(pair.group, 0.0) + pair.confidence
    if not x or not np.any(x):
        raise ValueError("No comparable, distinct outcomes")
    x, y = np.asarray(x), np.asarray(y)
    weights = np.asarray(w) / np.array([max(1.0, totals[g]) for g in groups])
    weights /= weights.sum()

    def objective(theta):
        diff = x @ theta
        nll = weights @ (np.logaddexp(0, diff) - y * diff)
        grad = x.T @ (weights * (expit(diff) - y))
        return nll + l2 * (theta @ theta) / 2, grad + l2 * theta

    result = minimize(objective, np.zeros(len(FIELDS)), jac=True, method="L-BFGS-B")
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(result.message)
    return Ranker(tuple(result.x))
