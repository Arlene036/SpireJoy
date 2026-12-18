"""Matched A10 evaluation with paired resampling by start across both heroes."""

import json
import sys
import time
from pathlib import Path

import numpy as np

from g5_eval import paired
from g6_eval import COLS
from g7_eval import evaluate
from g7_margin import tabulate
from g8_collect import (
    ARMS,
    OUT,
    PLAN,
    ROLES,
    ROOT,
    TEST,
    digest,
    manifest,
    weights,
    write,
)
from g8_run import BIN, label_for, policy, validate

KEYS = (*ARMS, "boost", "ramp", "ramp_off")
COMPARISONS = [
    *PLAN["primary"],
    "gate-start",
    "joy-win",
    "joy-off",
    "gate_off-off",
    "boost-gate",
    "boost-gate_off",
    "ramp-gate",
    "ramp-ramp_off",
    "ramp-boost",
    "ramp-win",
    "ramp_off-gate_off",
]
DEST = Path("results/graph8.json")


def compare(rows, heroes):
    out = {}
    for pair in COMPARISONS:
        a, b = pair.split("-")
        values = paired({"test": rows[a], "plain": rows[b]}, heroes, TEST)["test-plain"]
        if not np.isfinite(values).all():
            raise ValueError("undefined statistic")
        out[pair] = values
    return out


def main():
    ref = json.loads(Path("results/graph7.json").read_text())["community"]
    if manifest() != json.loads((OUT / "lock.json").read_text()):
        raise ValueError("collection mismatch")
    cells, rows, train = {}, {}, {}
    for key in KEYS:
        if "--follow" in sys.argv:
            for _ in range(1800):
                if all(
                    (OUT / key / f"{h}-{s}.gz").is_file() for h in ROLES for s in TEST
                ):
                    break
                time.sleep(1)
        label = label_for(key)
        info = json.loads((ROOT / label / "summary.json").read_text())
        if info["actors"] != list(map(digest, weights(label))):
            raise ValueError("changed actors")
        if key != "start":
            if (
                info["data"] != json.loads((OUT / "batch.json").read_text())
                or info["sample"] != manifest()
                or info["start"] != digest(ROOT / ARMS["start"] / "joint.pt")
                or any(digest(Path(p)) != d for p, d in info["sources"].items())
            ):
                raise ValueError("unmatched training")
            train[label] = info
        cells[key], rows[key] = evaluate(
            key, ref, panel=(validate(key), policy(key), TEST)
        )
    diffs = {h: compare(rows, [h]) for h in ROLES}
    diffs["all"] = compare(rows, ROLES)
    write(
        DEST,
        {
            "cells": cells,
            "community": ref,
            "paired": diffs,
            "paired_columns": COLS,
            "plan": PLAN,
            "train": train,
            "sim": digest(BIN),
            "reward": manifest()["rm"],
            "arms": {k: label_for(k) for k in KEYS},
        },
    )
    write(Path("results/graph8-margins.json"), tabulate(KEYS, OUT, TEST))


if __name__ == "__main__":
    main()
