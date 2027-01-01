"""Alternative terminal rule for combat that matures late within an act."""

from math import isclose
from statistics import fmean

from joyrm.earned111 import earned
from joyrm.settled30 import credit, scalar, window


def score(rows, won):
    rows = list(rows)
    by_act = {a: [] for a in (1, 2, 3)}
    k = earned(rows)
    for act, clear, value in rows:
        by_act[act].append(value if clear else 0.0)
    tail = sum(sum(v[-4:]) for v in by_act.values()) / 12
    avg = fmean(x[2] for x in rows) if rows else 0.0
    w = int(won)
    if w not in (0, 1) or not 0 <= tail <= k + 1e-10:
        raise ValueError("invalid outcome")
    return {
        "L": tail,
        "K": k,
        "J": avg,
        "standard": (w + 0.90 * k + 0.10 * avg) / 2,
        "late": (w + 0.60 * k + 0.40 * tail) / 2,
    }


def evaluate(g, reference=None):
    fights = g["bosses"]
    ordered = [fights[str(i)] for i in range(len(fights))]
    items = [
        (b["act"], b["cleared"], scalar(credit(b, limit=window(b, True))[0]))
        for b in ordered
    ]
    if [a for a, _, _ in items] != sorted(a for a, _, _ in items):
        raise ValueError("invalid act order")
    values = score(items, g["won"])
    if reference is not None and not isclose(
        values["standard"], reference, abs_tol=1e-9
    ):
        raise ValueError("unexpected terminal score")
    return values
