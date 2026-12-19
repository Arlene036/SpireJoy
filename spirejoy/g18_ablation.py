"""Extend inference-only removal to both full blocks. The first 128 starts were inspected."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g15_eval import differences, evaluate, evidence
from g18_eval import check
from g18_run import EXTRA, FOLDER, OUT, ROLES, TEST, digest, play, relation, write

REST = [s for s in TEST if s not in EXTRA]
ARMS = ("guide", "off")
FIRST = Path("results/graph18-subset.json")
LOCK = OUT / "extra-control.json"


def design():
    subset = json.loads(FIRST.read_text())
    if not subset["subset_only"] or subset["locks"] != check():
        raise ValueError("different policies")
    if len(REST) != 872 or set(REST) & set(EXTRA) or sorted(REST + EXTRA) != TEST:
        raise ValueError("invalid extension")
    return {
        "inspected": digest(FIRST),
        "locks": check(),
        "new": REST,
        "code": digest(Path(__file__)),
        "note": "Frozen inference only. First 128 seeds inspected per hero before extending. The two 436-seed blocks are reported separately from the pilot.",
    }


def compare():
    spec = design()
    if spec != json.loads(LOCK.read_text()):
        raise ValueError("design drift")
    reference = json.loads(Path("results/graph15.json").read_text())["community"]
    cells, rows = {}, {}
    for k in ARMS:
        cells[k], rows[k] = evaluate(k, reference, (FOLDER / k, relation(k), TEST))
    results = {}
    for name, seeds in [("pilot", EXTRA), ("fresh", REST), ("all", TEST)]:
        values = {
            k: {h: {s: rows[k][h][s] for s in seeds} for h in ROLES} for k in ARMS
        }
        stats = {
            k: {
                h: {a: sum(int(x[a]) for x in v.values()) for a in ("wins", "high")}
                for h, v in u.items()
            }
            for k, u in values.items()
        }
        paired = {
            j: differences(values, h, pairs=[ARMS], panels=(seeds,))["guide-off"]
            for j, h in [("all", ROLES), *((h, [h]) for h in ROLES)]
        }
        results[name] = {"per_hero": len(seeds), "counts": stats, "paired": paired}
    subset = json.loads(FIRST.read_text())
    for k in ARMS:
        for h in ROLES:
            for a, d in results["pilot"]["counts"][k][h].items():
                if subset["cells"][k][h][a] != d:
                    raise ValueError("changed pilot")
    write(
        Path("results/graph18-ablation.json"),
        {"spec": spec, "cells": cells, "panels": results},
    )
    evidence(
        arms=ARMS,
        panel=TEST,
        folder=FOLDER,
        switches=(ARMS,),
        relation=relation,
        edition="18-ablation",
    )


if __name__ == "__main__":
    if sys.argv[1] == "evaluate":
        compare()
    else:
        write(LOCK, design())
        with ThreadPoolExecutor(int(sys.argv[1])) as pool:
            list(pool.map(play, [("off", h, s) for s in REST for h in ROLES]))
