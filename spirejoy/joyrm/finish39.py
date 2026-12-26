"""Independent run-end alternative. Stop credit for unproductive trailing turns on losses."""

from joyrm.settled30 import credit, scalar, trace, window
from v9_score import raw


def horizon(b):
    limit = window(b, True)
    if b["cleared"]:
        return limit
    ticks, _ = trace(b, limit=limit)
    events = b["events"]
    return max(
        (
            events[j][1][0]
            for j, _, amount in [*raw(b, limit, True)["ledger"], *ticks]
            if amount > 0 and events[j][1][3][0] == "hit"
        ),
        default=0,
    )


def truncate(b):
    n = horizon(b)
    if not n:
        return dict.fromkeys(("burst", "chain", "flow", "reuse"), 0.0)
    return credit(b, limit=n)[0]


def adjust(game, original):
    if not game["bosses"]:
        return original
    b = max(game["bosses"].items(), key=lambda kv: int(kv[0]))[1]
    if b["cleared"]:
        return original
    full = credit(b, limit=window(b, True))[0]
    cut = truncate(b)
    axes = {
        k: max(0.0, v + (cut[k] - full[k]) / len(game["bosses"]))
        for k, v in original["axes"].items()
    }
    return dict(original, axes=axes, joy=scalar(axes))
