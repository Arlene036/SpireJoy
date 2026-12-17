"""Diagnostic for realized returns after processing the hand. No policy inputs."""

from collections import Counter

from v9_score import finish_play, raw


def markers(boss):
    """Find turns with manual hand processing, extra draw and realized output.

    A transfer is a discard or removal of another instance during a manual
    play. The extra draw can happen before or after it, but the newly drawn
    instance must play after the transfer. Its own scope must contain a hit
    on enemy HP before that enemy acts. This is temporal, not causal.
    """
    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    paid = {
        p
        for i, p, amount in graph["ledger"]
        if events[i][1][3][0] == "hit"
        and amount > 0
        and events[p][1][0] == events[i][1][0]
        and not any(x[3][0] == "enemy" for _, x in events[p : i + 1])
    }
    active = []
    blocked = False
    out = set()
    discarded = {}
    draws = {}
    transfers = []
    last_zero = -1
    tick = None
    for i, (t, en, _, e) in events:
        if tick != t:
            tick = t
            blocked = False
            discarded.clear()
            draws.clear()
            transfers.clear()
        if en <= 0:
            last_zero = i
        tag = e[0]
        if tag == "enemy":
            blocked = True
        valid = t > 0 and not blocked
        if tag == "finish":
            finish_play(active, graph["nodes"], e[1])
        elif tag == "play":
            active.append(i)
            acquired = draws.pop(e[1], None)
            prior = discarded.pop(e[1], None)
            if e[3] and prior is not None:
                acquired = prior
            if valid and acquired is not None and transfers and i in paid:
                out.add((t, "linked"))
                if e[3] and prior is not None:
                    out.add((t, "automatic"))
                if min(acquired, transfers[-1]) > last_zero:
                    out.add((t, "positive"))
        elif valid and tag == "draw":
            discarded.pop(e[1], None)
            if e[3]:
                draws.pop(e[1], None)
            else:
                draws[e[1]] = i
        elif valid and tag in ("discard", "burn", "gen"):
            acquired = draws.pop(e[1], None)
            discarded.pop(e[1], None)
            if tag == "discard" and acquired is not None:
                discarded[e[1]] = acquired
            if tag != "gen" and active:
                play = events[active[-1]][1][3]
                if not play[3] and play[1] != e[1]:
                    transfers.append(i)
                    out.add((t, "processed"))
    return out


def summarize(game):
    if not game["won"]:
        return {}
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete final fights")
    result = Counter()
    for boss in game["bosses"].values():
        seen = markers(boss)
        for key in ("processed", "linked", "positive", "automatic"):
            turns = {t for t, k in seen if k == key}
            result[key] |= int(bool(turns))
            result[key + "_early"] |= int(any(t <= 3 for t in turns))
            result[key + "_repeat"] |= int(len(turns) >= 2)
    return result
