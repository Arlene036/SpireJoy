"""Terminal rules on the *observed suffix* of a replay. No prefix or policy features."""

from math import isfinite
from statistics import fmean

from joyrm.settled30 import credit, scalar, window


def settle(fights, won):
    """One (clear, J_b) per observed fight. Death ends the progress window."""
    if type(won) is not bool or not fights:
        raise ValueError("suffix required")
    for clear, j in fights:
        if type(clear) is not bool or not isfinite(j) or not 0 <= j <= 1.0000001:
            raise ValueError("missing or invalid outcome")
    clears = [float(c) for c, _ in fights]
    if won and not all(clears):
        raise ValueError("inconsistent finish")
    short = fmean((clears + [float(won)] * 4)[:4])
    progress = 0.40 * won + 0.30 * clears[0] + 0.30 * short
    effects = 0.5 * fights[0][1] + 0.5 * fmean(j for _, j in fights)
    return {
        "S": progress,
        "T": effects,
        "first": int(clears[0]),
        "four": short,
        "won": int(won),
    }


def evaluate(events, first, won):
    if not 0 <= first < len(events):
        raise ValueError("bad suffix boundary")
    inputs = []
    for i in range(first, len(events)):
        b = events[str(i)]
        inputs.append((b["cleared"], scalar(credit(b, limit=window(b, True))[0])))
    return settle(inputs, won)


def advantages(rows):
    """Leave-one-out deviations. Identical progress may still have different effects."""
    if len(rows) < 2:
        raise ValueError("siblings required")
    factor = len(rows) / (len(rows) - 1)
    means = {k: fmean(r[k] for r in rows) for k in ("S", "T")}
    return [tuple((row[k] - means[k]) * factor for k in ("S", "T")) for row in rows]
