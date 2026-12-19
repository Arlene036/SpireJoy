"""Structural audit on singleton support contexts, independent of all games and labels."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from g6_run import graph
from g7_fit import features
from g10_edges import connected
from g15_model import signal
from kg_build import GRAPH
from kg_run import write


def probe(name, candidate, held):
    x = features([held], [(17, int(candidate))], 2)[0]
    return {
        "held": held,
        "features": x.tolist(),
        "direct": float(signal(x)),
        "edges": [connected(held, name), connected(name, held)],
    }


def summarize(name, candidate, groups):
    memberships = {}
    for i, group in enumerate(groups):
        for item in group:
            memberships.setdefault(item, set()).add(i)
    points = {k: probe(name, candidate, k) for k in memberships}
    counts = Counter()
    for a, b in combinations(points, 2):
        if not memberships[a].isdisjoint(memberships[b]):
            continue
        left, right = points[a], points[b]
        same = left["features"] == right["features"]
        counts.update(
            distinct_roles=1,
            same_direct=int(left["direct"] == right["direct"]),
            same_ten=int(same),
            same_ten_and_flags=int(same and left["edges"] == right["edges"]),
        )
    return counts, points


def main():
    g = graph()
    src = {x["id"]: x for x in json.loads(GRAPH.read_text())["nodes"]}
    totals, rows, examples = Counter(), {}, {}
    for vid, name in g["targets"].items():
        groups = g["sources"].get(name, [])
        c, points = summarize(name, vid, groups)
        if c["distinct_roles"]:
            totals.update(c)
            totals.update(eligible=1, affected=int(c["same_ten_and_flags"] > 0))
            rows[name] = c
        if name == "MASTER_PLANNER":
            for held in ("ACROBATICS", "BACKFLIP", "CORROSIVE_WAVE"):
                i = next(i for i, group in enumerate(groups) if held in group)
                examples[held] = {
                    **points[held],
                    "group": src[name]["groups"][i]["need"],
                }
    print(totals, examples)
    write(
        Path("results/graph16-semantics.json"),
        {
            "test": "One held partner at a time. Compare two partners of a fixed candidate from disjoint need groups. Act 2. Excludes entity embeddings and contextual message values.",
            "total": totals,
            "candidates": rows,
            "example": examples,
        },
    )


if __name__ == "__main__":
    main()
