"""Independent terminal rule. Keep fight semantics fixed, vary only time weights."""

from math import isfinite
from statistics import mean

from joyrm.scratch27 import evaluate as baseline
from joyrm.settled30 import WEIGHTS, credit, scalar, window

HALF_LIFE = 4.0


def recent(values):
    """Average across the observed fights, including the final fight on defeat."""
    if any(not isfinite(x) or not 0 <= x <= 1 for x in values):
        raise ValueError("expected bounded fight scores")
    if not values:
        return 0.0
    weights = [2 ** (-i / HALF_LIFE) for i in range(len(values))]
    return sum(w * q for w, q in zip(weights, reversed(values), strict=True)) / sum(
        weights
    )


def evaluate(game, *, full):
    result = baseline(game)
    fights = game["bosses"]
    rows = []
    for i in range(len(fights)):
        b = fights[str(i)]
        rows.append(credit(b, limit=window(b, full))[0])
    result["axes"] = {k: mean(r[k] for r in rows) if rows else 0.0 for k in WEIGHTS}
    result["average"] = scalar(result["axes"])
    result["joy"] = recent([scalar(r) for r in rows])
    return result
