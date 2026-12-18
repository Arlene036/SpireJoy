"""Matched W-only and conditional graph trials. Human choices never enter any fit."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g5_eval import paired
from g6_eval import COLS
from g6_run import graph
from g7_eval import evaluate
from g10_pairs import compare
from g11_use import inspect_game
from g12_use import turns
from g13_support import analyze
from g13_use import energy_chain
from g14_collect import OUT, ROLES, ROOT, START, TEST, digest, read, write
from g14_cycle import cycle
from g14_fit import ALPHA, CONFIG, STEPS, sources
from g14_run import ARMS, PAIRS, SWITCHES, check, config, lock, protocol
from kg_report import GRAPH, PACKAGE, Pulse

DEST = Path("results/graph14.json")


def verify():
    if json.loads((OUT / "protocol.json").read_text()) != protocol():
        raise ValueError("different evaluation protocol")
    training = {}
    for key, (joy, strength) in CONFIG.items():
        base = ROOT / ARMS[key]
        row = json.loads((base / "summary.json").read_text())
        r = config(key)
        if (
            row["sampling"] != digest(OUT / "sampling.json")
            or row["data"] != digest(OUT / "inputs.json")
            or row["start"] != digest(ROOT / START / "joint.pt")
            or row["weights"] != digest(base / "joint.pt")
            or row["key"] != key
            or row["payment"] != ("JoyRM16" if joy else "W")
            or row["conditional"] != strength
            or r["conditional"] != strength
            or row["coefficient"] != ALPHA
            or row["sources"] != sources()
            or len(row["history"]) != STEPS + 1
            or row["history"][0]["max_log_error"] > 0.003
            or any(
                v["usage"]["max_skip_error"] > 2e-5
                for v in row["history"]
                if strength is not None
            )
        ):
            raise ValueError(("invalid training", key))
        training[key] = row
    if any(t["coverage"] != training["split"]["coverage"] for t in training.values()):
        raise ValueError("unequal menus")
    return training


def differences(rows, heroes):
    out = {}
    for a, b in PAIRS:
        x = paired({"test": rows[a], "plain": rows[b]}, heroes, TEST)["test-plain"]
        if not np.isfinite(x).all():
            raise ValueError("undefined difference")
        out[a + "-" + b] = x
    return out


def main():
    ref = json.loads(Path("results/graph13.json").read_text())["community"]
    table, rows = {}, {}
    for k in ARMS:
        table[k], rows[k] = evaluate(k, ref, panel=(lock(k), config(k), TEST))
    diff = {h: differences(rows, [h]) for h in ROLES}
    diff["all"] = differences(rows, ROLES)
    write(
        DEST,
        {
            "cells": table,
            "community": ref,
            "plan": protocol(),
            "paired": diff,
            "paired_columns": COLS,
            "train": verify(),
            "reward": digest(PACKAGE),
        },
    )


def evidence():
    catalog = graph()
    info = {n["id"]: n for n in json.loads(GRAPH.read_text())["nodes"]}
    stats = {k: {h: Counter() for h in ROLES} for k in ARMS}
    contrasts = {a + "-" + b: {h: Counter() for h in ROLES} for a, b in SWITCHES}
    support = {k: {} for k in ARMS}
    for h in ROLES:
        pulse = Pulse(h)
        views = {k: [] for k in ARMS}
        heads = {k: config(k) for k in ARMS}
        for s in TEST:
            games, flags = {}, {}
            for k in ARMS:
                (g,) = read(OUT / k / f"{h}-{s}.gz")
                check(g, heads[k])
                c, flags[k] = inspect_game(g, pulse, catalog)
                if g["won"]:
                    for boss in g["bosses"].values():
                        values = turns(boss)
                        values.update(energy_chain(boss))
                        values.update({"cycle_" + i: v for i, v in cycle(boss).items()})
                        c.update(values)
                        if flags[k][0]:
                            c.update({"high_" + i: v for i, v in values.items()})
                stats[k][h].update(c)
                games[k] = g
                views[k].append({"picks": g["picks"], "kg": g["kg"]})
            for a, b in SWITCHES:
                contrasts[a + "-" + b][h].update(
                    compare(games[a], games[b], flags[a], flags[b], catalog)
                )
        for k in ARMS:
            support[k][h] = analyze(views[k], catalog, info)
            print(k, h, stats[k][h]["cycle_manual_replay"], flush=True)
    for name, data in (("use", stats), ("pairs", contrasts), ("support", support)):
        write(Path("results/graph14-" + name + ".json"), data)


if __name__ == "__main__":
    if "--evidence" in sys.argv:
        evidence()
    else:
        main()
