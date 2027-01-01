"""Terminal combat evidence. No policy imports, card lookups or player decisions."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import fmean

from joyrm.settled30 import credit, scalar, window
from joyrm.streak124 import paths


def settle(rows, won):
    """Each row has (act, room, cleared, J_b) from one observed fight."""
    fights = list(rows)
    if type(won) is not bool or not fights:
        raise ValueError("missing combat outcome")
    clears = Counter()
    passed = set()
    evidence = []
    for act, room, clear, value in fights:
        if not isfinite(value):
            raise ValueError("invalid joy")
        evidence.append((act, clear, value))
        if clear:
            clears[act] += 1
            if room == "boss":
                passed.add(act)
    # A multi-boss act is complete only on a confirmed finish or transition.
    acts = int(won) * 3 if won else max(row[0] for row in fights) - 1
    if not set(range(1, acts + 1)) <= passed:
        raise ValueError("missing act completion")
    slots = sum(min(clears[i], 4) for i in (1, 2, 3))
    key = (int(won), acts, slots)
    survival = 0.5 * int(won) + acts / 12 + slots / 48
    strength = list(paths(evidence))[-1]
    return {
        "progress": key,
        "S": survival,
        "T": strength,
        "J": fmean(y for _, _, y in evidence),
    }


def evaluate(events, won):
    rows = []
    for i in range(len(events)):
        b = events[str(i)]
        value = scalar(credit(b, limit=window(b, True))[0])
        rows.append((b["act"], b["room"], b["cleared"], value))
    return settle(rows, won)


def contrasts(records):
    """Each vector has zero mean. The second also sums to zero at every progress tier."""
    if len(records) < 2:
        raise ValueError("need multiple continuations")
    same = defaultdict(list)
    for i, r in enumerate(records):
        same[tuple(r["progress"])].append(i)

    def delta(x, group):
        if len(group) < 2:
            return 0.0
        return (x - fmean(group)) * len(group) / (len(group) - 1)

    s = [r["S"] for r in records]
    out = []
    for r in records:
        peers = same[tuple(r["progress"])]
        if any(s[i] != r["S"] for i in peers):
            raise ValueError("unequal survival at same progress")
        out.append(
            (
                delta(r["S"], s),
                delta(r["T"], [records[j]["T"] for j in peers]),
                len(peers),
            )
        )
    return out
