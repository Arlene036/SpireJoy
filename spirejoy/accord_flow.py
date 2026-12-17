"""Evaluation only. Do the same effective hits have evidence of both inputs?"""

from collections import Counter

from cascade_reward import transfers
from v9_score import Lots, finish_play, raw


def support(boss, *, turns_out=None):
    events = boss["events"]
    graph = raw(boss, k=max(1, max(x[0] for _, x in events)), detail=True)
    links, _ = transfers(events, graph)
    paid = {}
    active = []
    turn = None
    hits = {
        i: node
        for i, node, amount in graph["ledger"]
        if amount > 0 and events[i][1][3][0] == "hit"
    }
    counts = Counter()
    turns = set()
    for i, (t, en, _, e) in events:
        if t == 0:
            continue
        if turn != t:
            stopped = False
            turn = t
            lots = Lots()
            sources = set()
        tag = e[0]
        if tag == "enemy":
            stopped = True
        if tag == "finish":
            finish_play(active, graph["nodes"], e[1])
        elif tag == "gain" and not stopped:
            source = active[-1] if active and events[active[-1]][1][0] == t else None
            lots.gain(e[1], en, source)
        elif tag == "spend" and not stopped:
            sources.update(node for node, _ in lots.use(e[1], en))
        elif tag == "play":
            active.append(i)
            parents = graph["parents"][i]
            paid[i] = any(paid.get(p, False) for p in parents if events[p][1][0] == t)
            if not e[3]:
                paid[i] |= not sources.isdisjoint(parents)
                sources.clear()
        if not stopped and i in hits:
            node = hits[i]
            if events[node][1][0] != t:
                continue
            counts["scoped_hits"] += 1
            counts["replenished"] += int(bool(links[node]))
            counts["resourced"] += int(paid[node])
            if links[node] and paid[node]:
                counts["joint_hits"] += 1
                turns.add(t)
    if turns_out is not None:
        turns_out.extend(sorted(turns))
    counts["joint_turns"] = len(turns)
    return counts


def diagnostic(games, rows):
    result = Counter()
    for g, r in zip(games, rows, strict=True):
        if not g["won"]:
            continue
        stats = [support(boss) for boss in g["bosses"].values()]
        total = sum(stats, Counter())
        result.update(total)
        result.update(
            wins=1,
            joint=int(total["joint_hits"] > 0),
            both=int(all(x["joint_hits"] for x in stats)),
            multiple=int(total["joint_turns"] >= 2),
            high_joint=int(r["high"] and total["joint_hits"] > 0),
        )
    return result
