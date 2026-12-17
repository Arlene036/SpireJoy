"""End of run only. Require a second productive use after a real redraw."""

from math import sqrt

from delta_data import quality
from duet_reward import Duet
from v9_score import raw


def replay(boss):
    events = boss["events"]
    graph = raw(boss, k=max(1, max(row[0] for _, row in events)), detail=True)
    hits = {
        i: (node, amount)
        for i, node, amount in graph["ledger"]
        if amount > 0 and events[i][1][3][0] == "hit"
    }
    total = sum(max(0, e[2] - max(e[3], 0)) for _, (*_, e) in events if e[0] == "hit")
    if not total:
        raise ValueError("missing enemy damage")
    paths = {}
    turn = None
    linked = 0
    for i, (t, _, _, e) in events:
        if turn != t:
            turn = t
            stopped = t == 0
            paid = set()
            drawn = set()
            replayed = set()
            paths.clear()
        tag = e[0]
        if tag == "enemy":
            stopped = True
        if stopped:
            continue
        if tag == "gen":
            paid.discard(e[1])
            drawn.discard(e[1])
        elif tag == "draw" and e[1] in paid and not e[3]:
            drawn.add(e[1])
        elif tag == "burn":
            drawn.discard(e[1])
        elif tag == "play":
            uid = e[1]
            if (
                uid in drawn
                and graph["arrivals"][i]
                and graph["arrivals"][i][1] == "extra"
            ):
                replayed.add(i)
            drawn.discard(uid)
            paths[i] = {i}
            for p in graph["parents"][i]:
                paths[i].update(paths.get(p, ()))
        if i in hits:
            node, amount = hits[i]
            path = paths.get(node, set())
            if path.intersection(replayed):
                linked += amount
            paid.update(graph["nodes"][j] for j in path)
    if linked > total:
        raise ValueError("duplicate damage")
    return sqrt(linked / total)


def recurrence(game):
    if type(game["won"]) is not bool:
        raise ValueError("missing outcome")
    if not game["won"]:
        return 0.0
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete run")
    a, b = sorted(replay(boss) for boss in game["bosses"].values())
    return 0.35 * a + 0.65 * b


def payout(w, q, loop):
    if w not in (0, 1) or not 0 <= q <= w or not 0 <= loop <= w:
        raise ValueError("invalid terminal signal")
    return w * (0.04 + 0.96 * (0.8 * q**3 + 0.2 * loop))


class Loom(Duet):
    def terms(self, game):
        w = float(game["won"])
        q = float(quality([w, self.base.target(game), super().target(game)]))
        loop = recurrence(game)
        return w, payout(w, q, loop), q, loop

    def target(self, game):
        return self.terms(game)[1]
