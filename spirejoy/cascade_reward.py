"""Terminal, event-only payoff for within-turn resupply with a traceable use."""

import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

from pulse_reward import REFERENCE, Pulse
from switch_reward import normalize
from v9_collect import digest
from v9_score import finish_play, raw

KNOTS = Path(__file__).with_name("results") / "cascade-knots.json"


def transfers(events, graph):
    """Associate a play with its current arrival only, before enemy action."""
    turn = None
    active = []
    ready, pending = set(), set()
    links, refresh = {}, {}
    for i, (t, _, _, e) in events:
        tag = e[0]
        if turn != t:
            turn, stopped = t, False
            ready.clear()
            pending.clear()
        if tag == "enemy":
            stopped = True
        if tag == "finish":
            finish_play(active, graph["nodes"], e[1])
        elif tag == "play":
            uid = e[1]
            source = set()
            if t > 0 and not stopped:
                for parent in graph["parents"][i]:
                    if events[parent][1][0] == t:
                        source.update(links[parent])
                if e[3] and uid in pending:
                    refresh[i] = "auto"
                elif uid in ready:
                    refresh[i] = "draw"
                if i in refresh:
                    source.add(i)
            links[i] = source
            ready.discard(uid)
            pending.discard(uid)
            active.append(i)
        elif tag in ("draw", "discard", "gen", "burn"):
            uid = e[1]
            ready.discard(uid)
            pending.discard(uid)
            if tag == "draw" and not e[3]:
                ready.add(uid)
            if tag == "discard" and active and graph["nodes"][active[-1]] != uid:
                pending.add(uid)
    return links, refresh


def fight(boss):
    """Each effective damage unit counts once, even with several suppliers."""
    events = boss["events"]
    graph = raw(boss, k=max(1, max(e[0] for _, e in events)), detail=True)
    links, refresh = transfers(events, graph)
    total = sum(max(0, e[2] - max(e[3], 0)) for _, (*_, e) in events if e[0] == "hit")
    if not total:
        raise ValueError("missing enemy loss")
    damage, block = Counter(), Counter()
    paid = defaultdict(set)
    for i, node, amount in graph["ledger"]:
        t, _, _, e = events[i][1]
        if not links[node] or events[node][1][0] != t or amount <= 0:
            continue
        if e[0] == "hit":
            damage[t] += amount
            paid[t].update(links[node])
        elif e[0] == "incoming":
            block[t] += amount
    # Extra block alone cannot deepen a damage chain. No payoff from a dry loop.
    scores = []
    stats = Counter(
        attempts=len(refresh), enemy_loss=total, linked=sum(damage.values())
    )
    for t, amount in damage.items():
        k = len(paid[t])
        share = min(1.0, (amount + min(amount, block[t])) / total)
        scores.append(sqrt(share * k / (k + 2)))
        stats["productive"] += k
        stats["auto"] += sum(refresh[j] == "auto" for j in paid[t])
        stats["multiple"] += int(k >= 2)
        stats["reuse"] += int(len({graph["nodes"][j] for j in paid[t]}) < k)
    first, second = (sorted(scores, reverse=True) + [0.0, 0.0])[:2]
    return 0.75 * first + 0.25 * second, dict(stats)


def observe(game):
    if type(game["won"]) is not bool:
        raise ValueError("missing outcome")
    if not game["won"]:
        return 0.0, {}
    if len(game["bosses"]) != 2:
        raise ValueError("incomplete outcome")
    stats = Counter()
    values = []
    for boss in game["bosses"].values():
        score, facts = fight(boss)
        stats.update(facts)
        values.append(score)
    return 0.65 * max(values) + 0.35 * min(values), dict(stats)


class Cascade:
    def __init__(self, role):
        d = json.loads(KNOTS.read_text())
        if d["base"] != digest(REFERENCE):
            raise ValueError("changed calibration source")
        self.q = d["roles"][role]["quantiles"]
        self.base = Pulse(role)

    def target(self, game):
        return max(self.base.target(game), normalize(observe(game)[0], self.q))


if __name__ == "__main__":
    from tempo_reward import calibrate

    print(json.dumps(calibrate(measure=observe), indent=2, allow_nan=False))
