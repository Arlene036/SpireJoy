"""Terminal evidence of complementary resources on a realized damage path."""

from collections import Counter
from math import sqrt

from cascade_reward import transfers
from reprise_reward import Reprise, observe
from switch_reward import normalize
from v9_score import Lots, finish_play, raw


def linked(boss):
    """Count each unit of effective damage once. Ignore work after the first enemy action.

    Each node inherits only evidence available when it starts. An active burn
    tags the current play from that event onward, not earlier hits or unrelated
    plays. It records an association and does not imply causality.
    """
    events = boss["events"]
    graph = raw(boss, k=max(1, max(t for _, (t, *_) in events)), detail=True)
    _, refreshed = transfers(events, graph)
    hits = {
        i: (node, amount)
        for i, node, amount in graph["ledger"]
        if events[i][1][3][0] == "hit" and amount > 0
    }
    total = sum(max(0, e[2] - max(0, e[3])) for _, (*_, e) in events if e[0] == "hit")
    if not total:
        raise ValueError("missing enemy damage")
    tags = {}
    active = []
    turn = None
    counts = Counter(total=total)
    turns = set()
    for i, (t, en, _, event) in events:
        if turn != t:
            turn = t
            stopped = t == 0
            lots = Lots()
            paid = set()
        tag = event[0]
        if tag == "enemy":
            stopped = True
        if tag == "finish":
            finish_play(active, graph["nodes"], event[1])
        elif tag == "play":
            active.append(i)
            tags[i] = set()
            if stopped:
                continue
            parents = graph["parents"][i]
            for p in parents:
                if events[p][1][0] == t:
                    tags[i].update(tags[p])
            if i in refreshed:
                tags[i].add(refreshed[i])
            if not event[3]:
                if paid.intersection(parents):
                    tags[i].add("energy")
                paid.clear()
        if stopped:
            continue
        source = active[-1] if active and events[active[-1]][1][0] == t else None
        if tag == "gain":
            lots.gain(event[1], en, source)
        elif tag == "spend":
            paid.update(node for node, _ in lots.use(event[1], en))
        elif (
            tag == "burn" and source is not None and event[1] != graph["nodes"][source]
        ):
            tags[source].add("burn")
        if i not in hits:
            continue
        node, amount = hits[i]
        path = tags[node]
        if events[node][1][0] != t or len(path) < 2:
            continue
        counts["linked"] += amount
        counts["+".join(sorted(path))] += amount
        turns.add(t)
    counts["turns"] = len(turns)
    if counts["linked"] > total:
        raise ValueError("duplicate hit")
    return sqrt(counts["linked"] / total), counts


def evidence(game):
    if type(game["won"]) is not bool:
        raise ValueError("boolean outcome required")
    if not game["won"]:
        return 0.0, Counter()
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete terminal encounters")
    (lo, hi) = sorted(
        (linked(b) for b in game["bosses"].values()), key=lambda row: row[0]
    )
    return 0.65 * hi[0] + 0.35 * lo[0], lo[1] + hi[1]


class Duet(Reprise):
    def target(self, game):
        return (
            0.5 * self.parent.target(game)
            + 0.25 * normalize(observe(game)[0], self.q)
            + 0.25 * evidence(game)[0]
        )
