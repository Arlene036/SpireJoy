"""Supplementary 3x arm and the distinction between live 3x and training at 3x."""

import json
from pathlib import Path

import numpy as np

from g4_probe import movement
from g5_eval import paired
from g5_probe import shifted
from g6_eval import COLS, evaluate
from g6_high import ACTOR, EXTRA, NAME, trained
from g6_panel import PANEL
from g6_probe import relation
from g6_run import OUT, ROLES, manifest, write
from kg_fit import parent
from kg_monitor import instruments
from kg_panel import fixed
from kg_run import ROOT, digest, weights

DEST = Path("results/graph6-extra.json")


def inspect(model):
    import torch

    fn, ix, _, _, _ = instruments()
    net = parent()
    checkpoint = torch.load(
        ROOT / ACTOR / "joint.pt", map_location="cpu", weights_only=True
    )
    net.load_state_dict(checkpoint["model"])
    if checkpoint["relation"].tolist() != model["weights"]:
        raise ValueError("parameter export mismatch")
    for j, path in enumerate(weights(ACTOR)):
        p = OUT / f"check-extra-{j}.e2ew"
        net.export(p, j == 1, ACTOR, draft=j == 2)
        if digest(p) != digest(path):
            raise ValueError("actor mismatch")
        p.unlink()
    rows = list(fixed())
    raw = fn(net)[: len(rows)]
    delta = relation(rows, model)
    live = shifted(raw, delta)
    control = np.load(OUT / "fixed.npz")
    np.savez(OUT / "extra.npz", raw=raw, live=live, delta=delta)
    result = {}
    for h, i in ix.items():
        result[h] = {
            "direct": movement(raw[i], live[i], delta[i]),
            "bare": movement(control["plain"][i], raw[i], delta[i]),
            "refit": movement(control["extra"][i], live[i], delta[i]),
        }
    return result


def main():
    m = trained()
    plan = json.loads((OUT / "extra-plan.json").read_text())
    if (
        plan["protocol"] != digest(Path("g6_high.py"))
        or plan["starts"] != PANEL
        or json.loads((EXTRA / "config.json").read_text())
        != manifest(ACTOR, m, PANEL, False)
    ):
        raise ValueError("extra manifest")
    ref = json.loads(Path("results/graph5.json").read_text())["community"]
    cells, rows = {}, {}
    cells[NAME], rows[NAME] = evaluate(NAME, ref, extra=(EXTRA, m))
    for k in ("plain", "strong", "w"):
        cells[k], rows[k] = evaluate(k, ref)
    effects = {}
    for h in [*ROLES, "all"]:
        effects[h] = {}
        for k in ("plain", "strong", "w"):
            outcome = paired(
                {NAME: rows[NAME], "plain": rows[k]},
                ROLES if h == "all" else [h],
                PANEL,
            )
            effects[h]["triple-" + k] = outcome["triple-plain"]
    report = {
        "plan": plan,
        "train": json.loads((ROOT / ACTOR / "summary.json").read_text()),
        "cells": cells,
        "fixed": inspect(m),
        "paired": effects,
        "columns": COLS,
    }
    write(DEST, report)
    print(report["fixed"])


if __name__ == "__main__":
    main()
