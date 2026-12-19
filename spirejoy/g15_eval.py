"""Matched W-only and conditional graph trials. Human choices never enter any fit."""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from g5_eval import paired
from g5_evidence import trace
from g6_diagnose import planner, support
from g6_eval import COLS
from g6_evidence import outcome
from g6_run import graph
from g7_run import audit, legacy
from g10_pairs import compare
from g11_eval import wait_for
from g11_use import inspect_game
from g12_use import turns
from g13_support import analyze
from g13_use import energy_chain
from g14_cycle import cycle
from g15_collect import OUT, ROLES, ROOT, START, TEST, digest, read, write
from g15_fit import ALPHA, BOUND, STEPS, sources
from g15_run import (
    ARMS,
    CONFIG,
    EXTRA,
    PAIRS,
    PRIMARY,
    check,
    config,
    lock,
    protocol,
    starts,
)
from joy17_rewards import add
from joy17_rewards import check as frozen
from joyrm.joy17 import Joy17RewardModel
from kg_report import GRAPH, TERMS, Pulse, context, load_vocab, observe_run, summarize

DEST = Path("results/graph15.json")


def verify():
    if json.loads((OUT / "protocol.json").read_text()) != protocol():
        raise ValueError("different evaluation protocol")
    training = {}
    for key, (column, strength) in CONFIG.items():
        base = ROOT / ARMS[key]
        row = json.loads((base / "summary.json").read_text())
        r = config(key)
        expected = (
            max(
                p["weight"]
                for p in row["curve"]
                if max(a["kl"] for a in p["roles"]) <= BOUND
            )
            if strength == "auto"
            else strength or 0.0
        )
        if (
            row["sampling"] != digest(OUT / "sampling.json")
            or row["data"] != digest(OUT / "inputs.json")
            or row["start"] != digest(ROOT / START / "joint.pt")
            or row["weights"] != digest(base / "joint.pt")
            or row["key"] != key
            or row["payment"] != ("W", "JoyRM16", "JoyRM17")[column]
            or row["lambda"] != expected
            or r["lambda"] != row["lambda"]
            or row["rm"] != frozen()
            or row["labels"] != digest(OUT / "labels" / "records.json")
            or row["coefficient"] != ALPHA
            or row["sources"] != sources()
            or len(row["history"]) != STEPS + 1
            or row["initial"]["max_log_error"] > 0.003
            or any(v["usage"]["max_skip_error"] > 2e-5 for v in row["history"])
        ):
            raise ValueError(("invalid training", key))
        training[key] = row
    if any(t["coverage"] != training["guide"]["coverage"] for t in training.values()):
        raise ValueError("unequal menus")
    return training


def differences(rows, heroes, *, pairs=PAIRS, panels=(EXTRA, TEST)):
    out = {}
    for a, b in pairs:
        panel = sorted(set(rows[a][heroes[0]]) & set(rows[b][heroes[0]]))
        if panel not in panels:
            raise ValueError("incomplete or different panel")

        def subset(k, panel=panel):
            return {h: [rows[k][h][s] for s in panel] for h in heroes}

        x = paired({"test": subset(a), "plain": subset(b)}, heroes, panel)["test-plain"]
        if not np.isfinite(x).all():
            raise ValueError("undefined difference")
        out[a + "-" + b] = x
    return out


class Terminal:
    """Feed the common summary routine the Joy17 components without modifying its rules."""

    def __init__(self):
        self.judge = Joy17RewardModel()
        self.stats = Counter()

    def evaluate(self, g):
        if "kg" in g or "fork" in g:
            raise ValueError("metadata leak")
        self.receipt = self.judge.evaluate(g)
        return self.receipt


def evaluate(key, community, panel):
    src, head, indices = panel
    vocab = load_vocab()
    roles = json.loads(GRAPH.read_text())["roles"]
    table, rows = {}, {}
    for h in ROLES:
        pulse = Pulse(h)
        counts = {
            k: Counter()
            for k in ("follow", "support", "witnesses", "changed", "planner", "local")
        }
        judge = Terminal()
        data = rows[h] = {}
        caps = 0
        for s in indices:
            wait_for(src / f"{h}-{s}.gz")
            (g,) = read(src / f"{h}-{s}.gz")
            counts["local"].update(audit(g, head))
            g = legacy(g)
            caps += int(bool(g.get("cap")))
            links = context(g, vocab, roles)
            for v in links.values():
                v.pop("matched", None)
            if h == "Silent":
                counts["planner"].update(planner(g))
            counts["support"].update(support(g))
            a, b = outcome(g)
            counts["changed"].update(a)
            counts["witnesses"].update(b)
            t = trace(g)
            counts["follow"].update(t)
            g.pop("kg")
            # The legacy adapter fills common columns from the supplied scorer.
            # Replace the historical component view with the actual Joy17 receipt below.
            item = observe_run(g, h, "joy16", judge, pulse, vocab, roles)
            add(judge.stats, judge.receipt, item["high"])
            if g["won"]:
                q = judge.receipt["rule17"]
                item.update({u: q[u] for u in ("P", *TERMS)})
            if item["reward"] != judge.receipt["reward"]:
                raise ValueError("stale rule")
            item.update(links=links, witness=t["with_transfer"])
            data[s] = item
        report = table[h] = summarize(list(data.values()), community[h])
        report.update(**counts, caps=caps, receipt=judge.stats)
        print(
            key,
            h,
            report["wins"],
            report["high"],
            counts["local"]["changed"],
            counts["follow"]["with_transfer"],
            caps,
            flush=True,
        )
    return table, rows


def main(small=False):
    train = verify()
    ref = json.loads(Path("results/graph14.json").read_text())["community"]
    table, rows = {}, {}
    for k in ARMS:
        table[k], rows[k] = evaluate(
            k, ref, (lock(k), config(k), EXTRA if small else starts(k))
        )
    diff = {h: differences(rows, [h]) for h in ROLES}
    diff["all"] = differences(rows, ROLES)
    write(
        OUT / "subset.json" if small else DEST,
        {
            "cells": table,
            "community": ref,
            "plan": protocol(),
            "paired": diff,
            "paired_columns": COLS,
            "train": train,
            "reward": frozen(),
            "subset_only": small,
        },
    )


SWITCHES = [("guide", "off")]


def evidence(
    *,
    arms=PRIMARY,
    panel=TEST,
    folder=OUT,
    switches=SWITCHES,
    relation=config,
    edition=15,
):
    catalog = graph()
    info = {n["id"]: n for n in json.loads(GRAPH.read_text())["nodes"]}
    stats = {k: {h: Counter() for h in ROLES} for k in arms}
    contrasts = {a + "-" + b: {h: Counter() for h in ROLES} for a, b in switches}
    support = {k: {} for k in arms}
    for h in ROLES:
        pulse = Pulse(h)
        views = {k: [] for k in arms}
        heads = {k: relation(k) for k in arms}
        for s in panel:
            games, flags = {}, {}
            for k in arms:
                wait_for(folder / k / f"{h}-{s}.gz")
                (g,) = read(folder / k / f"{h}-{s}.gz")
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
            for a, b in switches:
                contrasts[a + "-" + b][h].update(
                    compare(games[a], games[b], flags[a], flags[b], catalog)
                )
        for k in arms:
            support[k][h] = analyze(views[k], catalog, info)
            print(k, h, stats[k][h]["cycle_manual_replay"], flush=True)
    for name, data in (("use", stats), ("pairs", contrasts), ("support", support)):
        write(Path(f"results/graph{edition}-{name}.json"), data)


if __name__ == "__main__":
    if "--evidence" in sys.argv:
        evidence()
    else:
        main("--subset" in sys.argv)
