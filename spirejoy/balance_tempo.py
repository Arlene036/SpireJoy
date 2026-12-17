"""Evaluation only. Distinguish two copies from redrawing one physical card."""

from collections import Counter, defaultdict

from curve_reuse import audit_fight
from v9_score import raw
from vector_report import games


def copies(boss):
    """First turn with two manual damaging plays of one type by distinct UIDs."""
    events = boss["events"]
    trace = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    damaged = {node for i, node, _ in trace["ledger"] if events[i][1][3][0] == "hit"}
    seen = defaultdict(set)
    for i, (t, _, _, e) in events:
        if e[0] == "enemy":
            seen.clear()
        if i not in damaged or t <= 0 or e[0] != "play" or e[3]:
            continue
        ids = seen[t, e[2]]
        ids.add(e[1])
        if len(ids) >= 2:
            return t
    return None


def tempo(g):
    """Count at most once per win. The two bosses have separate clocks."""
    if not g["won"]:
        return {}
    if len(g["bosses"]) != 2:
        raise ValueError("incomplete records")
    examples = []
    turns = []
    for b in g["bosses"].values():
        audit_fight(b, examples=examples)
        turns.append(copies(b))
    first = min((e[0] for e in examples), default=None)
    second = min((t for t in turns if t), default=None)
    return {
        "redrawn": int(first is not None),
        "first_1_to_3": int(first is not None and first <= 3),
        "first_4_to_6": int(first is not None and 4 <= first <= 6),
        "first_after_6": int(first is not None and first > 6),
        "copies": int(second is not None),
        "copies_first_1_to_3": int(second is not None and second <= 3),
        "copies_without_redraw_pair": int(second is not None and not first),
    }


def tally(path, role, starts, rows):
    counts = Counter()
    high = Counter()
    for g, row in zip(games(path, role, starts), rows, strict=True):
        events = tempo(g)
        counts.update(events)
        if row["high"]:
            high.update(events)
    return {"wins": dict(counts), "high": dict(high)}
