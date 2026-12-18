"""Same-seed follow-up, kept separate from the primary comparisons."""

import json
import sys
from pathlib import Path

import numpy as np

from g5_eval import paired
from g6_eval import COLS
from g7_eval import evaluate
from g7_view import page
from g14_collect import ROLES, TEST, write
from g14_dose import EXTRA, manifest, panel, registered
from g14_eval import DEST
from g14_probe import (
    OUT,
    choices,
    complete,
    conditional,
    contexts,
    fixed,
    inputs,
    movement,
    verify,
)
from g14_refine import verify as check_training
from g14_run import config, lock

EXPERIMENT = Path("results/graph14-dose.json")
TESTS = [
    ("large", "largeW"),
    ("large", "loff"),
    ("large", "strong"),
    ("large", "eight"),
    ("eight", "up"),
]


def probe():
    import torch

    torch.set_num_threads(2)
    meta, indices, pairs = contexts()
    rows = complete(list(fixed()), indices, pairs, np.stack([x for _, x in meta]))
    menus = [
        (d, r["opts"], r["act"])
        for (_, _, _, _, d, _), (r, _) in zip(rows, meta, strict=True)
    ]
    pair = inputs(meta, menus)
    scored = choices(pair, "large", ["full", "off", "reverse", "left"])
    a = {k: np.stack(z) for k, z in scored.items()}
    assert np.array_equal(a["full"].argmax(1) == 3, a["off"].argmax(1) == 3)
    result = {}
    for h, ix in indices.items():
        result[h] = {
            "switch": {
                k: movement(v[ix], a["full"][ix], np.stack([meta[i][1] for i in ix]))
                for k, v in a.items()
                if k != "full"
            },
            "response": {k: conditional(v, pairs[h]) for k, v in a.items()},
        }
    n = sum(map(len, indices.values()))
    np.savez_compressed(OUT / "extra.npz", large=a["full"][:n], loff=a["off"][:n])
    page(OUT, "knowledge/compare14.html")
    return result


def validate():
    check_training()
    with registered():
        p = probe()
        parity = {
            k: {h: verify(k, h, relation=panel(k)[1]) for h in ROLES} for k in EXTRA
        }
    write(
        Path("results/graph14-dose-probe.json"),
        {"plan": manifest(), "fixed": p, "parity": parity},
    )


def report():
    plan = manifest()
    trials = check_training()
    ref = json.loads(DEST.read_text())
    rows = {}
    cells = {}
    with registered():
        for k in [*EXTRA, "strong", "up"]:
            data = panel(k) if k in EXTRA else (lock(k), config(k), TEST)
            cells[k], rows[k] = evaluate(k, ref["community"], panel=data)
            if k not in EXTRA and json.loads(json.dumps(cells[k])) != ref["cells"][k]:
                raise ValueError("different reference")
    comparisons = {}
    for h in [*ROLES, "all"]:
        heroes = ROLES if h == "all" else [h]
        comparisons[h] = {
            a + "-" + b: paired({"test": rows[a], "plain": rows[b]}, heroes, TEST)[
                "test-plain"
            ]
            for a, b in TESTS
        }
    write(
        EXPERIMENT,
        {
            "plan": plan,
            "paired_columns": COLS,
            "paired": comparisons,
            "cells": cells,
            "train": trials,
        },
    )


if __name__ == "__main__":
    if "--probe" in sys.argv:
        validate()
    else:
        report()
