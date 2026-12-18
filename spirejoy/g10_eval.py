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
from g9_collect import DATA, HIGH, ROLES, ROOT, digest, lock, planned, weights, write
from g9_collect import OUT as BASE
from g10_run import ARMS, BIN, KEYS, OUT, TEST, policy
from g10_sim import COMPARISONS, validate

DEST = Path("results/graph10.json")


def compare(rows, heroes):
    out = {}
    for pair in COMPARISONS:
        a, b = pair.split("-")
        # Panel alternates between two independent seed ranges. Resample inside each range.
        order = list(range(0, len(TEST), 2)) + list(range(1, len(TEST), 2))

        def sorted_rows(k, order=order):
            return {h: [rows[k][h][i] for i in order] for h in heroes}

        values = paired(
            {"test": sorted_rows(a), "plain": sorted_rows(b)},
            heroes,
            [TEST[i] for i in order],
        )["test-plain"]
        if not np.isfinite(values).all():
            raise ValueError("undefined statistic")
        out[pair] = values
    return out


def main():
    ref = json.loads(Path("results/graph9.json").read_text())["community"]
    registry = lock(planned())
    if registry != json.loads((BASE / "lock.json").read_text()):
        raise ValueError("collection mismatch")
    cells, rows, train = {}, {}, {}
    for key in KEYS:
        if "--follow" in sys.argv:
            for _ in range(8000):
                if all(
                    (OUT / key / f"{h}-{s}.gz").is_file() for h in ROLES for s in TEST
                ):
                    break
                time.sleep(1)
        label = ARMS[key]
        info = json.loads((ROOT / label / "summary.json").read_text())
        if info["actors"] != list(map(digest, weights(label))):
            raise ValueError("changed actors")
        if label not in train:
            if (
                info["sample"] != digest(BASE / "lock.json")
                or info["start"] != digest(ROOT / HIGH / "joint.pt")
                or any(digest(Path(p)) != d for p, d in info["sources"].items())
                or info.get("tail") is not None
            ):
                raise ValueError("unmatched update")
            files = info["data"].pop("files")
            if set(files) != set(registry["roots"]) or any(
                digest(DATA / (k + ".gz")) != d for k, d in files.items()
            ):
                raise ValueError("fork hash")
            if train and info["data"] != train["win9"]["data"]:
                raise ValueError("different samples")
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
            "plan": json.loads((OUT / "protocol.json").read_text()),
            "train": train,
            "sim": digest(BIN),
            "reward": registry["parent"]["rm"],
            "arms": {k: ARMS[k] for k in KEYS},
        },
    )
    write(Path("results/graph10-margins.json"), tabulate(KEYS, OUT, TEST))


if __name__ == "__main__":
    main()
