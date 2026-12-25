"""Use the same frozen evaluator for every matched opening, including failed runs."""

import json
import sys
from pathlib import Path

from g15_eval import COLS, differences, evaluate, evidence
from g15_probe import verify
from g16_overlap import PACKAGE
from g21_collect import write
from g21_run import (
    ACTORS,
    EXTRA,
    FOLDER,
    MAIN,
    OUT,
    PAIRS,
    ROLES,
    TEST,
    design,
    digest,
    prepare,
    relation,
)

DEST = Path("results/graph21.json")


def check():
    if json.loads((OUT / "evaluation.json").read_text()) != design():
        raise ValueError("drift")
    return {k: prepare(k) for k in ACTORS}


def report(small, controls=False):
    keys = ("reference", "parent", "soft") if controls else tuple(ACTORS)
    if controls and not small:
        raise ValueError("control readout uses the matched subset")
    locks = {k: prepare(k) for k in keys} if controls else check()
    pairs = (
        [("soft", "parent"), ("soft", "reference"), ("parent", "reference")]
        if controls
        else PAIRS
    )
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    cells, rows = {}, {}
    for k in keys:
        seeds = EXTRA if small or k not in MAIN else TEST
        cells[k], rows[k] = evaluate(k, ref, (FOLDER / k, relation(k), seeds))
        if any(c["runs"] != len(seeds) for c in cells[k].values()):
            raise ValueError("missing runs")
    contrasts = {
        k: differences(rows, roles, pairs=pairs, panels=(EXTRA, TEST))
        for k, roles in [("all", ROLES), *((h, [h]) for h in ROLES)]
    }
    write(
        Path("results/graph21-controls.json")
        if controls
        else Path("results/graph21-subset.json")
        if small
        else DEST,
        {
            "design": design(),
            "locks": locks,
            "subset_only": small,
            "cells": cells,
            "paired": contrasts,
            "paired_columns": COLS,
            "reward": digest(PACKAGE),
        },
    )


def parity():
    import torch

    torch.set_num_threads(2)
    check()
    write(
        Path("results/graph21-parity.json"),
        {
            k: {
                h: verify(
                    k,
                    h,
                    actors=ACTORS,
                    relation=relation(k),
                    folder=FOLDER,
                    seed=TEST[0],
                )
                for h in ROLES
            }
            for k in ACTORS
        },
    )


if __name__ == "__main__":
    if "--evidence" in sys.argv:
        check()
        evidence(
            arms=MAIN,
            panel=TEST,
            folder=FOLDER,
            # First-change tracing requires the same frozen actor up to a graph toggle.
            switches=(),
            relation=relation,
            edition=21,
        )
        evidence(
            arms=tuple(ACTORS),
            panel=EXTRA,
            folder=FOLDER,
            switches=(("guide", "off"),),
            relation=relation,
            edition="21-subset",
        )
    elif "--controls" in sys.argv:
        report(True, controls=True)
    elif "--verify" in sys.argv:
        parity()
    else:
        report("--small" in sys.argv)
