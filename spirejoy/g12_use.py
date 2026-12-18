"""Follow draft deviations into combat. Separate hits, play resolutions and redraws."""

from collections import Counter, defaultdict
from pathlib import Path

from g6_run import graph
from g9_collect import ROLES, read, write
from g10_pairs import compare
from g11_eval import wait_for
from g11_use import inspect_game
from g12_run import ARMS, OUT, SWITCHES, TEST
from joyrm.realized import timeline
from kg_report import Pulse


def turns(boss):
    events, plays = timeline(boss)
    start, n = boss["original"]
    draws = defaultdict(list)
    for i, (_, _, _, e) in events:
        if e[0] == "draw":
            draws[e[1]].append(i)
    windows = defaultdict(list)
    for i, p in plays.items():
        hits = [a[1] for _, a in p.events["hit"] if a[5][0] == "self"]
        if hits:
            windows[p.turn].append((i, p, hits))
    out = Counter()
    for items in windows.values():
        out["damaging_turns"] += 1
        if sum(len(x) for _, _, x in items) < 2:
            continue
        out["repeated_hits"] += 1
        if len(items) == 1:
            out["one_play"] += 1
            out["one_play_one_target"] += len(set(items[0][2])) == 1
            continue
        out["multiple_plays"] += 1
        seen = {}
        reuse = redraw = without = auto = False
        for i, p, _ in items:
            if p.generated or p.uid not in range(start, start + n):
                continue
            prev = seen.get((p.uid, p.key))
            if prev is not None and prev < i:
                reuse = True
                if any(prev < j < i for j in draws[p.uid]):
                    redraw = True
                else:
                    without = True
                    auto |= bool(p.auto)
            seen[p.uid, p.key] = p.end
        out["turn_same_original"] += reuse
        out["redrawn"] += redraw
        out["no_observed_draw"] += without
        out["auto_no_observed_draw"] += auto
    return out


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
                        counter.update(count)
                        if flags[key][0]:
                            counter.update({"high_" + k: v for k, v in count.items()})
                stats[key][h].update(counter)
            for k, d in pairs.items():
                a, b = k.split("-")
                d[h].update(compare(games[a], games[b], flags[a], flags[b], catalog))
    print({k: sum(v["high"] for v in r.values()) for k, r in stats.items()}, flush=True)
    return stats, pairs


def main():
    stats, pairs = {}, {}
    for group in [
        ("prior", "binary"),
        ("joint", "off", "bypass"),
        ("direct", "focus", "win"),
    ]:
        a, b = collect(group)
        stats.update(a)
        pairs.update(b)
    if set(stats) != set(ARMS) or len(pairs) != len(SWITCHES):
        raise ValueError("missing group")
    write(Path("results/graph12-use.json"), stats)
    write(Path("results/graph12-pairs.json"), pairs)


if __name__ == "__main__":
    main()
