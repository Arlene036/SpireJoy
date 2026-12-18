"""Audit repetition, graph changes and combat outcomes without feeding them back to PPO."""

from collections import Counter, defaultdict
from pathlib import Path

from g6_run import graph
from g9_collect import ROLES, read, write
from g9_use import evidence, inspect
from g10_pairs import compare
from g11_eval import wait_for
from g11_run import ARMS, OUT, TEST
from joyrm.realized import timeline
from kg_report import Pulse, mesh_observe, strip, thin

PAIRS = [
    ("joy", "off"),
    ("cut", "off"),
    ("joy", "cut"),
    ("win", "wcut"),
    ("split", "swap"),
]


def repeat(b):
    """Each flag counts a fight once. Require positive direct damage in the player's turn."""
    events, plays = timeline(b)
    start, n = b["original"]
    deck = range(start, start + n)
    draws = defaultdict(list)
    for j, (_, _, _, a) in events:
        if a[0] == "draw":
            draws[a[1]].append(j)
    output = Counter(fights=1)
    last = {}
    copies = defaultdict(set)
    all_names = defaultdict(set)
    for i, p in plays.items():
        enemies = Counter(a[1] for _, a in p.events["hit"] if a[5][0] == "self")
        if not enemies:
            continue
        output["any_direct"] = 1
        key = (p.turn, p.key)
        all_names[key].add(i)
        if len(all_names[key]) > 1:
            output["same_name"] = 1
        if any(v >= 2 for v in enemies.values()):
            output["multi_hit"] = 1
        if p.generated or p.uid not in deck:
            output["generated"] = 1
            continue
        copies[key].add(p.uid)
        if len(copies[key]) > 1:
            output["different_originals"] = 1
        old = last.get(p.uid)
        if old and old.key == p.key and old.end < i:
            output["same_original"] = 1
            if any(old.end < j < i for j in draws[p.uid]):
                output["draw_return"] = 1
                if p.turn == old.turn:
                    output["draw_same_turn"] = 1
        last[p.uid] = p
    return output


def inspect_game(g, pulse, catalog):
    stats = inspect(g, catalog)
    high = False
    paid = set()
    if g["won"]:
        clean = {k: v for k, v in g.items() if k != "kg"}
        high = (
            pulse.target(thin(mesh_observe.strip(strip(clean))))
            >= pulse.reference["cut"]
        )
        fights = list(g["bosses"].values())
        for b in fights:
            paid.update(evidence(b)[2])
            flags = repeat(b)
            stats.update(flags)
            if high:
                stats.update({"high_" + k: v for k, v in flags.items()})
        stats.update(high=int(high))
    return stats, (high, paid)


def audit(arms):
    catalog = graph()
    pulse = {h: Pulse(h) for h in ROLES}
    use = {k: {h: Counter() for h in ROLES} for k in arms}
    pairs = {
        a + "-" + b: {h: Counter() for h in ROLES}
        for a, b in PAIRS
        if a in arms and b in arms
    }
    for s in TEST:
        for h in ROLES:
            games = {}
            flags = {}
            for k in arms:
                path = OUT / k / f"{h}-{s}.gz"
                wait_for(path)
                (games[k],) = read(path)
                stats, flags[k] = inspect_game(games[k], pulse[h], catalog)
                use[k][h].update(stats)
            for key, v in pairs.items():
                a, b = key.split("-")
                v[h].update(compare(games[a], games[b], flags[a], flags[b], catalog))
    print(
        arms,
        [(k, sum(c["high"] for c in d.values())) for k, d in use.items()],
        flush=True,
    )
    return use, pairs


def main():
    use, pairs = {}, {}
    for group in [
        ("joy", "cut", "off"),
        ("win", "wcut"),
        ("split", "swap"),
        ("deep", "wdeep"),
    ]:
        u, p = audit(group)
        use.update(u)
        pairs.update(p)
    if set(use) != set(ARMS) or len(pairs) != len(PAIRS):
        raise ValueError("incomplete panel")
    write(Path("results/graph11-use.json"), use)
    write(Path("results/graph11-pairs.json"), pairs)


if __name__ == "__main__":
    main()
