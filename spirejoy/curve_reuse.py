"""Independent video-inspired checks. Never called by the learner."""

from collections import Counter

from v9_score import raw
from vector_report import games

FIELDS = (
    "redraw",
    "paid_twice",
    "same_turn",
    "same_turn_no_zero",
    "same_turn_after_burn",
    "same_turn_surplus",
    "same_turn_three",
)


def audit_fight(boss, *, examples=None):
    """Only link adjacent manual plays of the same physical card after a redraw.

    Multiple hits from a single play count once. Count HP damage while the
    play was the current event source, not damage of its descendants.
    """
    events = boss["events"]
    graph = raw(boss, k=max(1, max(x[0] for _, x in events)), detail=True)
    hits = Counter()
    for outcome, node, amount in graph["ledger"]:
        if events[outcome][1][3][0] == "hit":
            hits[node] += amount
    plays = {}
    origins = {}
    streak = {}
    totals = Counter()
    for i, (turn, energy, _, e) in events:
        tag = e[0]
        if tag not in {"draw", "play", "discard", "burn", "gen"}:
            continue
        uid = e[1]
        if tag == "draw":
            origins[uid] = i
        elif tag != "play" or e[3]:
            origins.pop(uid, None)
            if tag in ("play", "burn", "gen"):
                plays.pop(uid, None)
                streak.pop(uid, None)
        else:
            prev = plays.get(uid)
            drawn = origins.pop(uid, -1)
            plays[uid] = i
            length = streak.get(uid, 1)
            streak[uid] = 1
            if prev is None or drawn <= prev or not turn:
                continue
            start, balance, _, _ = events[prev][1]
            if start < 1 or not 0 <= turn - start <= 1:
                continue
            totals["redraw"] += 1
            if not (hits[prev] > 0 and hits[i] > 0):
                continue
            totals["paid_twice"] += 1
            window = events[prev : i + 1]
            if start != turn or any(x[3][0] == "enemy" for _, x in window):
                continue
            totals["same_turn"] += 1
            if examples is not None:
                examples.append((turn, prev, i, hits[prev], hits[i]))
            streak[uid] = length + 1
            totals["same_turn_three"] += int(streak[uid] >= 3)
            totals["same_turn_no_zero"] += int(all(x[1] > 0 for _, x in window))
            totals["same_turn_surplus"] += int(energy > balance)
            totals["same_turn_after_burn"] += int(
                any(x[3][0] == "burn" and x[3][1] != uid for _, x in window)
            )
    return totals


def tally(path, role, starts):
    wins = 0
    counts = Counter()
    for g in games(path, role, starts):
        if g["won"]:
            wins += 1
            group = [audit_fight(b) for b in g["bosses"].values()]
            for key in FIELDS:
                counts[key] += int(any(b[key] for b in group))
    return {"wins": wins, "counts": dict(counts)}
