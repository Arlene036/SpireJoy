"""Post-score probe for repeated status activation, growth and a different attacking card.

An adjacent event is supporting evidence, not proof of causation. Missing source
ownership reduces confidence. These witnesses never modify the PPO scalar.
"""

from collections import defaultdict

from joyrm.realized import timeline
from joyrm.rise import closing_index


def inspect(boss, deck):
    events, plays = timeline(boss)
    s = boss["strength"]
    opened = boss["opening_index"]
    floor = max(0, s[opened])
    end = closing_index(events)
    if s[end] <= floor:
        return []
    sources = defaultdict(set)
    by_key = {}
    for i, p in plays.items():
        if p.generated or p.key not in deck:
            continue
        for j, a in p.events["power"]:
            if a[2] > 0 and a[3]:
                sources[a[1]].add(p.key)
                by_key.setdefault((a[1], p.key), p)
    seen = defaultdict(dict)
    for i, (t, _, _, a) in events[opened + 1 : end - 1]:
        if (
            a[0] != "flash"
            or t <= 0
            or len(a) > 2
            and a[2] != "self"
            or len(sources[a[1]]) != 1
        ):
            continue
        status = a[1]
        card = next(iter(sources[status]))
        source = by_key[status, card]
        n, _, _, gain = events[i + 1][1]
        if (
            t != n
            or source.turn >= t
            or gain[:2] != ["power", "Strength"]
            or not gain[3]
            or gain[2] <= 0
            or s[i + 2] <= max(s[i + 1], floor)
        ):
            continue
        for j, q in plays.items():
            if (
                j <= i + 1
                or q.turn != t
                or q.generated
                or q.key not in deck
                or q.key == card
                or s[j] < s[i + 2]
            ):
                continue
            hits = [h for h, _ in q.events["hit"] if s[h] >= s[i + 2]]
            if not hits:
                continue
            seen[card, status].setdefault(
                t,
                {
                    "turn": t,
                    "install": source.i,
                    "flash": i,
                    "owner_observed": len(a) > 2,
                    "growth": s[i + 2] - s[i + 1],
                    "attack": q.key,
                    "play": j,
                    "hits": hits,
                },
            )
            break
    return [
        {"source": key, "status": effect, "turns": list(rows.values())}
        for (key, effect), rows in sorted(seen.items())
        if len(rows) >= 2
    ]


def audit(game):
    deck = {k if isinstance(k, str) else k[0] for k in game["deck"]}
    return [inspect(b, deck) for b in game["bosses"].values()] if game["won"] else []
