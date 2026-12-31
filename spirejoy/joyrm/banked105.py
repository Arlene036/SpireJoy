"""Terminal-only alternative. Preserve each fight's four axes and the original score for audit."""

from math import fsum, isfinite
from statistics import mean

from joyrm.paired103 import battles
from joyrm.scratch27 import evaluate as baseline
from joyrm.settled30 import WEIGHTS, scalar


def banked(values, clears):
    paid = []
    for v, c in zip(values, clears, strict=True):
        if type(c) is not bool or not isfinite(v) or not 0 <= v <= 1:
            raise ValueError("invalid combat evidence")
        if c:
            paid.append(v)
    return min(1.0, fsum(paid) / 28.0)


def evaluate(g, *, full):
    if not full:
        raise ValueError("require full run")
    base = baseline(g)
    rows = battles(g)
    a = {k: mean(x[k] for x in rows) if rows else 0.0 for k in WEIGHTS}
    result = banked(
        [scalar(x) for x in rows],
        [g["bosses"][str(i)]["cleared"] for i in range(len(rows))],
    )
    return dict(base, axes=a, original=scalar(a), joy=result)
