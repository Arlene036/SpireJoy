"""Attribute recurrent, productive supply and payoff to physical instances."""

import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path

from cascade_reward import Cascade, transfers
from pulse_reward import REFERENCE
from switch_reward import normalize
from v9_collect import digest
from v9_score import raw

KNOTS = Path(__file__).with_name("results") / "reprise-knots.json"


def recurrence(table):
    """Each packet is assigned at most once per role. Repeated hits share a turn."""
    mass = count = late = 0
    for turns in table.values():
        if len(turns) >= 2:
            a, b = sorted(turns.values(), reverse=True)[:2]
            mass += 2 * sqrt(a * b)
            count += 1
            late += int(sorted(turns)[1] >= 3)
    return mass, count, late


def fight(boss, *, detail=None):
    events = boss["events"]
    g = raw(boss, k=max(1, max(x[0] for _, x in events)), detail=True)
    _, refresh = transfers(events, g)
    total = sum(max(0, e[2] - max(0, e[3])) for _, (*_, e) in events if e[0] == "hit")
    if not total:
        raise ValueError("missing enemy loss")
    stopped = set()
    suppliers = {}
    output, supply = defaultdict(Counter), defaultdict(Counter)
    linked = 0
    for i, (t, _, _, e) in events:
        if e[0] == "enemy":
            stopped.add(t)
        if e[0] == "play" and t > 0 and t not in stopped:
            upstream = set()
            for p in g["parents"][i]:
                if p in suppliers and events[p][1][0] == t:
                    upstream.add(g["nodes"][p])
                    upstream.update(suppliers[p])
            suppliers[i] = upstream
    first_enemy = {t: i for i, (t, _, _, e) in reversed(events) if e[0] == "enemy"}
    for i, node, amount in g["ledger"]:
        t, _, _, e = events[i][1]
        if (
            e[0] != "hit"
            or node not in suppliers
            or events[node][1][0] != t
            or i >= first_enemy.get(t, len(events))
            or amount <= 0
        ):
            continue
        uid = g["nodes"][node]
        funders = suppliers[node] - {uid}
        if not funders and node not in refresh:
            continue
        linked += amount
        output[uid][t] += amount
        for u in sorted(funders):
            supply[u][t] += amount / len(funders)
    if detail is not None:
        detail.update(supply=supply, output=output)
    a, x, m = recurrence(supply)
    b, y, n = recurrence(output)
    if linked > total or max(a, b) > linked + 1e-6:
        raise ValueError("double-counted output")
    return sqrt(min(1.0, (a + b) / (2 * total))), {
        "enemy_loss": total,
        "linked": linked,
        "repeated_sources": x,
        "repeated_payoffs": y,
        "late": m + n,
        "recurring": int(x + y > 0),
    }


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
        value, facts = fight(boss)
        stats.update(facts)
        values.append(value)
    return 0.65 * max(values) + 0.35 * min(values), dict(stats)


class Reprise:
    def __init__(self, role):
        d = json.loads(KNOTS.read_text())
        if d["base"] != digest(REFERENCE):
            raise ValueError("changed calibration source")
        self.q = d["roles"][role]["quantiles"]
        self.parent = Cascade(role)
        self.base = self.parent.base

    def target(self, game):
        return 0.5 * self.parent.target(game) + 0.5 * normalize(
            observe(game)[0], self.q
        )


if __name__ == "__main__":
    from tempo_reward import calibrate

    print(json.dumps(calibrate(measure=observe), indent=2, allow_nan=False))
