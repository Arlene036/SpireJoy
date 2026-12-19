"""Supplemental inference ablation. Double only the direct term on the pilot."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g19_run as run
from g15_eval import differences, evaluate, evidence
from g15_probe import verify
from g19_run import ACTORS, EXTRA, FOLDER, OUT, ROLES, digest, relation, write

ARMS = ("heavy", "guide", "off")
PATH = FOLDER / "heavy"
MODELS = {**ACTORS, "heavy": ACTORS["guide"]}


def spec(k):
    if k != "heavy":
        return relation(k)
    r = relation("guide")
    return {**r, "lambda": 2 * r["lambda"]}


def seal():
    if spec("heavy")["lambda"] != 7:
        raise ValueError("unexpected reference")
    PATH.mkdir(exist_ok=True)
    write(PATH / "relation.json", spec("heavy"))
    write(
        PATH / "lock.json",
        {
            "code": digest(Path(__file__)),
            "runner": digest(Path(run.__file__)),
            "check": digest(run.ROOT / MODELS["heavy"] / "summary.json"),
            "design": digest(OUT / "evaluation.json"),
            "panel": EXTRA,
            "relation": digest(PATH / "relation.json"),
        },
    )


def report():
    import torch

    torch.set_num_threads(1)
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    cells, rows = {}, {}
    for k in ARMS:
        cells[k], rows[k] = evaluate(k, ref, (FOLDER / k, spec(k), EXTRA))
    parity = {
        h: verify(
            "heavy",
            h,
            relation=spec("heavy"),
            actors=MODELS,
            folder=FOLDER,
            seed=EXTRA[0],
        )
        for h in ROLES
    }
    pairs = [("heavy", "guide"), ("heavy", "off"), ("guide", "off")]
    paired = {
        key: differences(rows, heroes, pairs=pairs, panels=(EXTRA,))
        for key, heroes in [("all", ROLES), *((h, [h]) for h in ROLES)]
    }
    write(
        Path("results/graph19-weight.json"),
        {
            "seal": digest(PATH / "lock.json"),
            "parity": parity,
            "cells": cells,
            "paired": paired,
        },
    )
    evidence(
        arms=ARMS,
        panel=EXTRA,
        folder=FOLDER,
        switches=pairs,
        relation=spec,
        edition="19-weight",
    )


if __name__ == "__main__":
    seal()
    if sys.argv[1] == "eval":
        report()
    else:
        with (
            patch.object(run, "ACTORS", MODELS),
            ThreadPoolExecutor(int(sys.argv[1])) as pool,
        ):
            list(pool.map(run.play, [("heavy", h, s) for s in EXTRA for h in ROLES]))
