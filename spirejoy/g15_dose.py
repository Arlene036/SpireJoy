"""What happens after the first disagreement? Paired, held-out dose diagnostics."""

import json
from collections import Counter
from pathlib import Path

from g6_run import graph
from g10_pairs import compare, first_change
from g11_use import inspect_game
from g15_run import ARMS, EXTRA, OUT, ROLES, check, config, protocol, read, write
from kg_report import Pulse

PAIRS = [
    ("guide", "off"),
    ("boost", "boostOff"),
    ("double", "off"),
    ("double", "guide"),
    ("prior", "off"),
    ("learned", "off"),
    ("guide", "prior"),
    ("guide", "learned"),
]
DEST = Path("results/graph15-subset.json")


def main():
    src = json.loads((OUT / "subset.json").read_text())
    if not src["subset_only"] or src["plan"] != protocol():
        raise ValueError("wrong panel")
    table = src["cells"]
    catalog = graph()
    report = {}
    actors = sorted({k for pair in PAIRS for k in pair})
    if not set(actors) <= set(ARMS):
        raise ValueError("unknown comparison")
    heads = {k: config(k) for k in actors}
    for h in ROLES:
        pulse = Pulse(h)
        by_arm = {k: Counter() for k in actors}
        stats = report[h] = {
            a + "-" + b: {k: Counter() for k in ("all", "near", "far")}
            for a, b in PAIRS
        }
        for s in EXTRA:
            games, flags = {}, {}
            for k in actors:
                (g,) = read(OUT / k / f"{h}-{s}.gz")
                check(g, heads[k])
                _, flags[k] = inspect_game(g, pulse, catalog)
                by_arm[k].update(wins=int(g["won"]), high=int(flags[k][0]))
                games[k] = g
            for a, b in PAIRS:
                rows = stats[a + "-" + b]
                p, q = games[a], games[b]
                c = compare(p, q, flags[a], flags[b], catalog)
                rows["all"].update(c)
                j = first_change(p, q)
                if j is None:
                    continue
                z = q["kg"][j][5]
                # For comparisons with a nonzero reference use its actual scores.
                gap = z[q["picks"][j][3]] - z[p["picks"][j][3]]
                if gap < 0 or c["card_card"] != 1:
                    raise ValueError("different acceptance or invalid rank")
                rows["near" if gap <= 1.5 else "far"].update(c)
        if any(table[k][h][f] != v for k, r in by_arm.items() for f, v in r.items()):
            raise ValueError("subset summary mismatch")
        print(h, flush=True)
    write(
        DEST,
        {
            "cells": table,
            "paired": src["paired"],
            "paired_columns": src["paired_columns"],
            "openings_per_hero": len(EXTRA),
            "first": report,
        },
    )


if __name__ == "__main__":
    main()
