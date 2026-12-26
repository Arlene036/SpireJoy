"""Training-only credit on repeated losses. Independent of the policy and terminal J."""

from joyrm.settled30 import trace, window
from v9_score import raw


def damage(b):
    limit = window(b, True)
    ticks, _ = trace(b, limit=limit)
    events = b["events"]
    paid = {j: n for j, _, n in ticks}
    for j, _, amount in raw(b, limit, True)["ledger"]:
        if events[j][1][3][0] == "hit":
            if j in paid:
                raise ValueError("duplicate damage attribution")
            paid[j] = amount
    return sum(paid.values())


def failures(b, trials, wins, counts, *, apply):
    if any(wins):
        return wins
    if not trials or len(trials) != len(wins) or any(t[2] is not False for t in trials):
        raise ValueError("expected only lost trials")
    room = b["room"]
    counts[room + "_failed"] += 1
    ds = [damage({"events": v[3], "observed": v[4], "boss": b["boss"]}) for v in trials]
    scores = [0.35 * d / (100 + d) for d in ds]
    if max(ds) > min(ds):
        counts[room + "_distinct"] += 1
        counts[room + "_enabled"] += int(apply)
        counts[room + "_gap"] += max(scores) - min(scores)
    return scores if apply else wins
