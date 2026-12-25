"""Follow-up after the first 128/hero graph toggle. No policy changes.

Run only the extra off-policy simulations. The main study supplies the
on-policy traces. Keep the discovery panel separate from confirmation.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import g19_run as runner
from g15_eval import COLS, differences, evaluate
from g21_collect import pin, write
from g22_eval import DEST
from g22_run import (
    ACTORS,
    EXTRA,
    FOLDER,
    ROLES,
    TEST,
    design,
    digest,
    prepare,
    relation,
)

UNSEEN = [s for s in TEST if s not in EXTRA]
PLAN = Path("results/graph22-confirm-plan.json")
ARMS = ("guide", "off")


def preregister():
    if len(UNSEEN) != 872 or set(UNSEEN) & set(EXTRA) or UNSEEN != sorted(set(UNSEEN)):
        raise ValueError("panel mismatch")
    if not PLAN.exists() and any(
        (FOLDER / k / f"{h}-{s}.gz").exists()
        for s in UNSEEN
        for h in ROLES
        for k in ARMS
    ):
        raise ValueError("new outcomes already available")
    pin(
        PLAN,
        {
            "analysis": digest(Path(__file__)),
            "design": design(),
            "locks": {k: prepare(k) for k in ARMS},
            "confirm": UNSEEN,
            "trigger": "First 128 Ironclad openings had 26 vs 40 high wins for graph on vs off",
            "primary": "Ironclad paired Pulse high wins per start, guide minus off. Paired stratified bootstrap, two-sided 95% interval.",
            "other": "Silent and win rates are descriptive. Keep the original 128 outcomes separate.",
        },
    )


def collect(n):
    preregister()
    with (
        patch.multiple(runner, FOLDER=FOLDER, ACTORS=ACTORS),
        ThreadPoolExecutor(n) as pool,
    ):
        list(pool.map(runner.play, (("off", h, s) for s in UNSEEN for h in ROLES)))


def report():
    preregister()
    community = json.loads(Path("results/graph15.json").read_text())["community"]
    result = json.loads(DEST.read_text())
    subset = json.loads(Path("results/graph22-subset.json").read_text())
    if (
        result["subset_only"]
        or not subset["subset_only"]
        or not result["locks"] == subset["locks"]
        or result["design"] != design()
    ):
        raise ValueError("not evaluated")
    cells, rows = {}, {}
    for k in ARMS:
        if prepare(k) != result["locks"][k]:
            raise ValueError("models changed")
        cells[k], rows[k] = evaluate(k, community, (FOLDER / k, relation(k), UNSEEN))
        for h, c in cells[k].items():
            if c["runs"] != len(UNSEEN):
                raise ValueError("incomplete")
            if k == "guide" and any(
                c[x] + subset["cells"][k][h][x] != result["cells"][k][h][x]
                for x in ("runs", "wins", "high")
            ):
                raise ValueError("unpaired")
    contrasts = {
        h: differences(rows, [h], pairs=[ARMS], panels=(UNSEEN,))["guide-off"]
        for h in ROLES
    }
    out = {"plan": digest(PLAN), "cells": cells, "paired": contrasts, "columns": COLS}
    print(contrasts)
    write(Path("results/graph22-confirm.json"), out)


if __name__ == "__main__":
    if "--plan" in sys.argv:
        preregister()
    elif "--report" in sys.argv:
        report()
    else:
        collect(int(sys.argv[1]))
