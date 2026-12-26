"""Outcome transformation and same-state comparisons, without card or player labels."""

import numpy as np


def bonus(x, arm):
    if arm == "win":
        return 0.0
    if arm == "bridge":
        return 0.15 * x["elite"] + 0.35 * (x["acts"] >= 1)
    if arm not in ("horizon", "confirm", "single"):
        raise ValueError(arm)
    return (
        0.1 * (x["acts"] >= 1)
        + 0.2 * (x["acts"] >= 2)
        + 0.2 * min(1.0, max(0.0, (x["floor"] - 1) / 48))
    )


def total(x, arm):
    if arm == "win":
        return float(x["won"])
    return (x["won"] + x["joy"]) * 0.5 + bonus(x, arm)


def best(scores):
    i = int(np.argmax(scores))
    return i if np.min(scores[i] - np.delete(scores, i)) > 1e-8 else None


def identify(logits, scores):
    if (
        len(logits) < 2
        or scores.shape != (3, len(logits))
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid comparison")
    p = np.exp(logits - logits.max())
    p /= p.sum()
    chosen = best(scores[0])
    top = int(logits.argmax())
    if chosen is None or chosen == top or p[chosen] >= 0.01:
        return None
    return chosen, top, all(best(q) == chosen for q in scores[1:])


def choose(pool, arm, rng):
    good = [v for v in pool if v[-1]]
    if arm == "single":
        return rng.sample(pool, len(good))
    if arm == "confirm":
        return good
    return []
