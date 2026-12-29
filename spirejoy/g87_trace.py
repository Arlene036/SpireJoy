"""Read-only bounds on replay evidence. These functions cannot change JoyRM."""

from collections import Counter, defaultdict

from joyrm.realized import timeline
from joyrm.settled30 import window
from v9_score import raw


def inspect_turn(events):
    """Compare observed block deltas with the recorded mutations within one turn.

    Bounds for each gain are marginal, not additive. The positive lower bound
    assumes the unlogged increases are pure top-ups. With arbitrary hidden
    replacement the only safe lower bound across a gap is zero.
    """
    gaps = Counter()
    previous = None
    for _, (_, _, amount, effect) in events:
        delta = {"block": 1, "incoming": -1}.get(effect[0], 0)
        before = amount - (delta * effect[1] if delta else 0)
        if previous is not None:
            if before > previous:
                gaps["up"] += before - previous
            elif before < previous:
                gaps["down"] += previous - before
        previous = amount
    return gaps


def bounds(events, pos):
    i, (t, _, after, event) = events[pos]
    if event[0] != "block" or event[1] <= 0 or any(e[0] != t for _, e in events):
        raise ValueError("one positive grant within a single turn required")
    units = min(event[1], after)
    gaps = inspect_turn(events[pos:])
    spent = sum(e[3][1] for _, e in events[pos + 1 :] if e[3][0] == "incoming")
    low = 0 if gaps["down"] else max(0, units - events[-1][1][2])
    return {
        "index": i,
        "generated": units,
        "unlogged_gain": gaps["up"],
        "unlogged_loss": gaps["down"],
        "observed_spend": spent,
        "additive_lower": min(low, spent),
        "possible_upper": min(units, spent),
    }


def reconciliation(battle):
    n = window(battle, True)
    turns = defaultdict(list)
    for i, e in battle["events"]:
        if 0 < e[0] <= n:
            turns[e[0]].append((i, e))
    counts = Counter()
    for seq in turns.values():
        gaps = inspect_turn(seq)
        counts.update(turns=1, up=int(bool(gaps["up"])), down=int(bool(gaps["down"])))
        if not gaps["up"] or gaps["down"]:
            continue
        for j, (_, e) in enumerate(seq):
            if e[3][0] != "block" or e[3][1] <= 0:
                continue
            x = bounds(seq, j)
            if x["unlogged_gain"] and x["possible_upper"]:
                counts.update(ambiguous_grants=1, additive_spent=x["additive_lower"])
    return counts


def reuse(battle):
    """After an active burn, count paid manual replays with or without a draw event."""
    if not battle.get("original"):
        return Counter(unobserved=1)
    first, n = battle["original"]
    originals = range(first, first + n)
    seq, plays = timeline(battle)
    burn = min(
        (
            i
            for p in plays.values()
            for i, e in p.events["burn"]
            if e[1] != p.uid and e[1] in originals
        ),
        default=None,
    )
    if burn is None:
        return Counter()
    valid = {
        node
        for i, node, k in raw(battle, window(battle, True), True)["ledger"]
        if seq[i][1][3][0] == "hit" and k > 0
    }
    last = {}
    draws = {}
    names = set()
    result = {"burn"}
    for i, (t, _, _, event) in seq:
        if i <= burn:
            continue
        if event[0] == "draw":
            draws[event[1]] = i
        if i not in valid:
            continue
        p = plays.get(i)
        if not p or p.auto:
            continue
        key = t, p.key
        if key in names:
            result.add("same_name")
        names.add(key)
        if p.uid not in originals:
            continue
        token = t, p.uid
        if token in last and 0 <= last[token] < i:
            result.add("same_uid")
            result.add(
                "with_draw" if draws.get(p.uid, -1) > last[token] else "no_draw_record"
            )
        last[token] = p.end
    return Counter(result)
