"""Validate paired training budgets and evaluate a previously frozen A10 panel."""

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
from g9_collect import OUT as PRIOR
from g11_extra import EXTRA, schedule, signature
from g11_fit import CONFIG
from g11_run import ARMS, BIN, COMPARISONS, OUT, TEST, policy, validate

DEST = Path("results/graph11.json")


def compare(rows, heroes):
    result = {}
    order = [*range(0, len(TEST), 2), *range(1, len(TEST), 2)]
    ordered = {
        k: {h: [group[h][i] for i in order] for h in heroes}
        for k, group in rows.items()
    }
    for name in COMPARISONS:
        a, b = name.split("-")
        value = paired(
            {"test": ordered[a], "plain": ordered[b]}, heroes, [TEST[i] for i in order]
        )["test-plain"]
        if not np.isfinite(value).all():
            raise ValueError("undefined rate")
        result[name] = value
    return result


def check_training():
    old = lock(planned())
    if json.loads((PRIOR / "lock.json").read_text()) != old:
        raise ValueError("collection drift")
    if json.loads((EXTRA / "protocol.json").read_text()) != signature(schedule()):
        raise ValueError("replay drift")
    hashes = {k: digest(DATA / (k + ".gz")) for k in old["roots"]}
    extra = {k: digest(EXTRA / (k + ".gz")) for k in old["roots"]}
    train = {}
    for key in ("joy", *CONFIG):
        label = ARMS[key]
        info = json.loads((ROOT / label / "summary.json").read_text())
        joy, split, extended = CONFIG.get(key, (True, False, False))
        data = info["data"]
        policy(key)
        if (
            info["payment"] != ("JoyRM16" if joy else "W")
            or info["gain"] != 32
            or info.get("split", False) != split
            or info["actors"] != list(map(digest, weights(label)))
            or info["sample"] != digest(PRIOR / "lock.json")
            or info["start"] != digest(ROOT / HIGH / "joint.pt")
            or any(digest(Path(p)) != d for p, d in info["sources"].items())
            or data.pop("files") != hashes
            or data.pop("extra", None) != (extra if extended else None)
            or data.pop("protocol", None)
            != (digest(EXTRA / "protocol.json") if extended else None)
            or len(info["history"]) != 5
            or info["history"][0]["max_log_error"] > 0.003
        ):
            raise ValueError(("mismatched training", key))
        if train and (
            data != train["joy"]["data"]
            or info["history"][0]["usage"] != train["joy"]["history"][0]["usage"]
        ):
            raise ValueError("different starts")
        train[key] = info
    return train, old["parent"]["rm"]


def wait_for(path):
    if "--follow" in sys.argv:
        for _ in range(10000):
            if path.exists():
                return
            time.sleep(2)
    if not path.exists():
        raise FileNotFoundError(path)


def main():
    ref = json.loads(Path("results/graph10.json").read_text())["community"]
    cells, rows = {}, {}
    for key in ARMS:
        for s in TEST:
            for h in ROLES:
                wait_for(OUT / key / f"{h}-{s}.gz")
        cells[key], rows[key] = evaluate(
            key, ref, panel=(validate(key), policy(key), TEST)
        )
    train, rm = check_training()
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
            "reward": rm,
            "arms": ARMS,
        },
    )
    write(Path("results/graph11-margins.json"), tabulate(ARMS, OUT, TEST))


if __name__ == "__main__":
    main()
