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
from g8_run import BIN
from g9_collect import (
    DATA,
    HIGH,
    OUT,
    PLAN,
    ROLES,
    ROOT,
    TEST,
    digest,
    lock,
    planned,
    weights,
    write,
)
from g9_run import ARMS, COMPARISONS, KEYS, policy, validate
from g9_tail import CACHE, verify_record

DEST = Path("results/graph9.json")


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
    ref = json.loads(Path("results/graph8.json").read_text())["community"]
    registry = lock(planned())
    if registry != json.loads((OUT / "lock.json").read_text()):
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
        if key == "sparse":
            if info["sample"] != registry["parent"]:
                raise ValueError("stale sparse control")
        elif label not in train:
            if (
                info["sample"] != digest(OUT / "lock.json")
                or info["start"] != digest(ROOT / HIGH / "joint.pt")
                or any(digest(Path(p)) != d for p, d in info["sources"].items())
            ):
                raise ValueError("unmatched training")
            for name, folder, ext in (("data", DATA, ".gz"), ("tail", CACHE, ".bin")):
                if info[name] is None:
                    if name != "tail" or key not in ("win", "wide"):
                        raise ValueError("unexpected missing suffix training")
                    continue
                files = info[name].pop("files")
                if set(files) != set(registry["roots"]) or any(
                    digest(folder / (k + ext)) != d for k, d in files.items()
                ):
                    raise ValueError("training cache mismatch")
                if name == "tail" and key == "postwin":
                    for k in files:
                        verify_record(k)
                if (
                    name == "data"
                    and "win9" in train
                    and train["win9"][name] != info[name]
                ):
                    raise ValueError("different samples")
                if (
                    name == "tail"
                    and "postwin9" in train
                    and train["postwin9"][name] != info[name]
                ):
                    raise ValueError("different suffixes")
        train[label] = train.get(label, info)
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
            "reward": registry["parent"]["rm"],
            "arms": {k: ARMS[k] for k in KEYS},
        },
    )
    write(Path("results/graph9-margins.json"), tabulate(KEYS, OUT, TEST))


if __name__ == "__main__":
    main()
