"""Only post-decision events can change the value assigned to a draft action."""

from math import isfinite
from statistics import fmean

from joyrm.settled30 import credit, scalar, window


def targets(rows, won, act):
    """Return progress and realized utility in each window, then full victory."""
    if type(won) is not bool or act not in (1, 2, 3):
        raise ValueError("invalid terminal status")
    for a, c, v in rows:
        if a < act or type(c) is not bool or not isfinite(v) or not 0 <= v <= 1.0000001:
            raise ValueError("bad future")
    if won and any(not c for _, c, _ in rows):
        raise ValueError("invalid win")
    # A victory before the third encounter completes the truncated window.
    n = max(1, len(rows[:3])) if won else 3
    passed = int(won or any(a > rows[0][0] for a, _, _ in rows))
    far = 0.5 * (passed + int(won))
    out = []
    for weighted in (False, True):
        v = [c * ((1 + j) / 2 if weighted else 1) for _, c, j in rows]
        immediate = v[0] if v else float(won)
        three = sum(v[:3]) / n if v else float(won)
        long = far * (
            (1 + fmean(j for _, _, j in rows)) / 2 if weighted and rows else 1
        )
        out.extend([immediate, three, long])
    return [*out, int(won), passed]


def evaluate(battles, start, won, act):
    if not 0 <= start <= len(battles):
        raise ValueError("invalid cut")
    rows = []
    for i in range(start, len(battles)):
        b = battles[str(i)]
        rows.append(
            (b["act"], b["cleared"], scalar(credit(b, limit=window(b, True))[0]))
        )
    return targets(rows, won, act)
