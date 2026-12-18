"""Frozen paired evaluation. Reward receives only simulator output."""

import json
from collections import Counter
from pathlib import Path

import numpy as np

from g5_eval import paired
from g5_evidence import trace
from g6_panel import ARMS, FOLDER, LOCK, PANEL, policy, validate
from g6_run import OUT, ROLES, audit, read, write
from kg_report import (
    GRAPH,
    PACKAGE,
    Joy16RewardModel,
    Pulse,
    context,
    load_vocab,
    observe_run,
    summarize,
)
from kg_run import ROOT, digest, weights

DEST = Path("results/graph6.json")
COLS = [
    "wins_per_start",
    "high_per_win",
    "high_per_start",
    "reward",
    "with_transfer_per_start",
]


def evaluate(key, community, *, extra=None):
    judge = Joy16RewardModel()
    vocab = load_vocab()
    roles = json.loads(GRAPH.read_text())["roles"]
    table, rows = {}, {}
    src, w = extra if extra else (validate(key), policy(key))
    for h in ROLES:
        pulse = Pulse(h)
        together = Counter()
        data = rows[h] = []
        caps = 0
        for s in PANEL:
            (g,) = read(src / f"{h}-{s}.gz")
            audit(g, w, False)
            caps += int(bool(g.get("cap")))
            links = context(g, vocab, roles)
            t = trace(g)
            together.update(t)
            g.pop("kg")
            item = observe_run(g, h, "joy16", judge, pulse, vocab, roles)
            item.update(links=links, witness=t["with_transfer"])
            data.append(item)
        report = table[h] = summarize(data, community[h])
        report.update(follow=together, caps=caps)
        print(
            key,
            h,
            report["wins"],
            report["high"],
            together["with_transfer"],
            caps,
            flush=True,
        )
    return table, rows


def compare(rows, heroes):
    # A common set of sampled starts for every policy and both heroes.
    result = paired(rows, heroes, PANEL)
    for name, ref in [("strong", "light"), ("light", "strong")]:
        result[f"{name}-{ref}"] = paired(
            {name: rows[name], "plain": rows[ref]}, heroes, PANEL
        )[name + "-plain"]
    if not all(np.isfinite(v).all() for v in result.values()):
        raise ValueError("undefined bootstrap statistics")
    return result


def main():
    if json.loads((OUT / "lock.json").read_text()) != LOCK:
        raise ValueError("changed evaluation plan")
    reference = json.loads(Path("results/graph5.json").read_text())["community"]
    cells, rows, train = {}, {}, {}
    for key, label in ARMS.items():
        info = json.loads((ROOT / label / "summary.json").read_text())
        if info["actors"] != list(map(digest, weights(label))) or info[
            "model"
        ] != digest(PACKAGE):
            raise ValueError("checkpoint mismatch")
        train[label] = info
        cells[key], rows[key] = evaluate(key, reference)
    for k in ("collection", "start"):
        for info in train.values():
            if info[k] != train["edgeplain"][k]:
                raise ValueError("unpaired training")
    for key in ("light", "strong", "rotate"):
        info = train[ARMS[key]]
        if info["history"][0]["max_log_error"] > 0.003:
            raise ValueError("stale PPO")
    results = {h: compare(rows, [h]) for h in ROLES}
    results["all"] = compare(rows, ROLES)
    write(
        DEST,
        {
            "plan": LOCK,
            "train": train,
            "community": reference,
            "cells": cells,
            "paired": results,
            "paired_columns": COLS,
            "reward": digest(PACKAGE),
            "graph": digest(GRAPH),
            "sim": json.loads((FOLDER / "w" / "config.json").read_text())["sim"],
        },
    )


if __name__ == "__main__":
    main()
