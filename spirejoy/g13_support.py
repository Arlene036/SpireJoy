"""Evaluation only. Stratify offer margins by existing support in each graph group."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_margin import difference
from g9_collect import ROLES, read, write
from g13_late import KEY as LATE
from g13_matched import KEY as CONTROL
from g13_run import ARMS, OUT, TEST
from kg_run import GRAPH


def analyze(games, catalog, info):
    by_card = defaultdict(list)
    for g in games:
        for p, (_, held, _, raw, _, z) in zip(g["picks"], g["kg"], strict=True):
            options = p[2]
            ids = defaultdict(list)
            for i, (kind, v) in enumerate(options):
                key = catalog["targets"].get(str(v)) if kind == 17 else None
                if key in catalog["sources"] and len(options) > 1:
                    ids[key].append(i)
            for k, positions in ids.items():
                before = max(difference(raw, i) for i in positions)
                after = max(difference(z, i) for i in positions)
                groups = catalog["sources"][k]
                n = [sum(v in members for v in held) for members in groups]
                by_card[k].append([before, after, p[3] in positions, *n])
    result = {}
    for k, entries in by_card.items():
        label = k.removesuffix("_CARD")
        a = np.array(entries)

        def aggregate(x):
            if len(x) == 0:
                return {"offers": 0, "picked": 0}
            return {
                "offers": len(x),
                "picked": int(x[:, 2].sum()),
                "lifted": int((x[:, 1] > x[:, 0] + 1e-5).sum()),
                "median_before": float(np.median(x[:, 0])),
                "median_after": float(np.median(x[:, 1])),
            }

        groups = []
        for j, (row, members) in enumerate(
            zip(info[label]["groups"], catalog["sources"][k], strict=True)
        ):
            if not members:
                continue
            matched = a[:, 3 + j]
            groups.append(
                {
                    "need": row["need"],
                    "none": aggregate(a[matched == 0]),
                    "one": aggregate(a[matched == 1]),
                    "multiple": aggregate(a[matched >= 2]),
                }
            )
        result[k] = {"all": aggregate(a), "groups": groups}
    return result


def main():
    info = {n["id"]: n for n in json.loads(GRAPH.read_text())["nodes"]}
    results = {}
    for k in [*ARMS, CONTROL, LATE]:
        results[k] = {}
        for h in ROLES:
            games = (read(OUT / k / f"{h}-{s}.gz")[0] for s in TEST)
            results[k][h] = analyze(games, graph(), info)
    write(Path("results/graph13-support.json"), results)


if __name__ == "__main__":
    main()
