"""Terminal evidence on adjacent battles. Only the four witnessed axes enter J."""

import itertools
from math import isfinite, sqrt
from statistics import mean

from joyrm.scratch27 import evaluate as baseline
from joyrm.settled30 import WEIGHTS, credit, scalar, window


def summaries(rows):
    if any(
        set(x) != set(WEIGHTS)
        or not all(isfinite(v) and 0 <= v <= 1 for v in x.values())
        for x in rows
    ):
        raise ValueError("incomplete or invalid axes")
    axes = {k: mean(x[k] for x in rows) if rows else 0.0 for k in WEIGHTS}
    pairs = [
        scalar({k: sqrt(a[k] * b[k]) for k in WEIGHTS})
        for a, b in itertools.pairwise(rows)
    ]
    old = scalar(axes)
    tail = max(pairs[-2:], default=0.0)
    peak = max(pairs, default=0.0)
    return {
        "axes": axes,
        "old": old,
        "full": 0.25 * old + 0.75 * tail,
        "peak": 0.25 * old + 0.75 * peak,
    }


def battles(g):
    fights = g["bosses"]
    return [
        credit(fights[str(i)], limit=window(fights[str(i)], True))[0]
        for i in range(len(fights))
    ]


def score(g, *, full, variant):
    if not full or variant not in ("old", "full", "peak"):
        raise ValueError("need observed full trajectory and known arm")
    result = baseline(g)
    labels = summaries(battles(g))
    return dict(result, joy=labels[variant], **labels)
