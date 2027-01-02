"""Measure repeated productive actions, separately from the fixed terminal reward."""

from collections import Counter, defaultdict

from joyrm.realized import timeline
from joyrm.settled30 import window
from v9_score import raw


def classify(hits, draws, burns):
    """hits contain only paid original plays, one row per manual play, ordered by event."""
    count = Counter()
    last = {}
    for start, finish, turn, uid, amount in hits:
        if amount <= 0:
            raise ValueError("unpaid action")
        count["paid_plays"] += 1
        if uid in last:
            end, old_turn = last[uid]
            between = [j for j in draws[uid] if 0 <= end < j < start]
            if between:
                count["redraw"] += 1
                if turn == old_turn:
                    count["same_turn"] += 1
                if any(i < max(between) and i > end for i in burns):
                    count["between"] += 1
                    if turn == old_turn:
                        count["fast_between"] += 1
        last[uid] = finish, turn
    return count


def observe(b):
    seq, plays = timeline(b)
    paid = Counter()
    by_turn = Counter()
    for event, node, amount in raw(b, window(b, True), True)["ledger"]:
        turn, _, _, d = seq[event][1]
        if d[0] == "hit" and amount > 0:
            paid[node] += amount
            by_turn[turn] += amount
    first, n = b["original"]
    ids = range(first, first + n)
    burns = {
        i
        for p in plays.values()
        for i, a in p.events["burn"]
        if a[1] != p.uid and a[1] in ids
    }
    draw = defaultdict(list)
    for j, (_, _, _, evt) in seq:
        if evt[0] == "draw":
            draw[evt[1]].append(j)
    hits = [
        (j, p.end, p.turn, p.uid, paid[j])
        for j, p in sorted(plays.items())
        if paid[j] and p.uid in ids and not p.auto
    ]
    counts = classify(hits, draw, burns)
    peak = max(by_turn.values(), default=0)
    counts.update(
        {
            "peak60": peak >= 60,
            "peak120": peak >= 120,
            "peak200": peak >= 200,
            "multiple_active_burns": len(burns) >= 2,
        }
    )
    return {k: 1 for k, v in counts.items() if v}
