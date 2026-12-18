"""Follow draft deviations into combat. Separate hits, play resolutions and redraws."""

from collections import Counter
from pathlib import Path

from g6_run import graph
from g9_collect import ROLES, read, write
from g10_pairs import compare
from g11_eval import wait_for
from g11_use import inspect_game
from g12_use import turns
from g13_matched import matched
from g13_run import ARMS, OUT, SWITCHES, TEST
from kg_report import Pulse


def energy_chain(boss):
    """Count a turn once per stage. A discard source, energy and a consumer must all resolve."""
    from joyrm.realized import timeline

    _, plays = timeline(boss)
    stages = {
        k: set()
        for k in (
            "discarded",
            "automatic",
            "refund",
            "spent",
            "productive",
            "block",
            "damage",
            "draw",
            "multi_trigger",
        )
    }
    for p in plays.values():
        if p.seen("discard"):
            stages["discarded"].add(p.turn)
        if p.auto and p.source is not None:
            stages["automatic"].add(p.turn)
            if p.seen("gain"):
                stages["refund"].add(p.turn)
        for j in p.funds:
            origin = plays[j]
            if not (
                origin.turn == p.turn
                and origin.auto
                and origin.source is not None
                and origin.seen("gain")
                and origin.end < p.i
            ):
                continue
            stages["spent"].add(p.turn)
            if any(
                q.source == origin.source and q.i != j and q.auto and q.turn == p.turn
                for q in plays.values()
            ):
                stages["multi_trigger"].add(p.turn)
            for kind, valid in (
                ("draw", p.drawn()),
                ("block", p.seen("block")),
                ("damage", p.seen("hit")),
            ):
                if valid:
                    stages[kind].add(p.turn)
                    stages["productive"].add(p.turn)
    return {"energy_" + k: len(v) for k, v in stages.items()}


def collect(arms):
    catalog = graph()
    pulse = {h: Pulse(h) for h in ROLES}
    stats = {k: {h: Counter() for h in ROLES} for k in arms}
    pairs = {
        a + "-" + b: {h: Counter() for h in ROLES}
        for a, b in SWITCHES
        if a in arms and b in arms
    }
    for s in TEST:
        for h in ROLES:
            games = {}
            flags = {}
            for key in arms:
                f = OUT / key / f"{h}-{s}.gz"
                wait_for(f)
                (g,) = read(f)
                counter, flags[key] = inspect_game(g, pulse[h], catalog)
                games[key] = g
                if g["won"]:
                    for boss in g["bosses"].values():
                        count = turns(boss)
                        count.update(energy_chain(boss))
                        counter.update(count)
                        if flags[key][0]:
                            counter.update({"high_" + k: v for k, v in count.items()})
                stats[key][h].update(counter)
            for k, d in pairs.items():
                a, b = k.split("-")
                d[h].update(compare(games[a], games[b], flags[a], flags[b], catalog))
    print({k: sum(v["high"] for v in r.values()) for k, r in stats.items()}, flush=True)
    return stats, pairs


@matched()
def main():
    stats, pairs = collect(ARMS)
    if set(stats) != set(ARMS) or len(pairs) != len(SWITCHES):
        raise ValueError("missing group")
    write(Path("results/graph13-use.json"), stats)
    write(Path("results/graph13-pairs.json"), pairs)


if __name__ == "__main__":
    main()
