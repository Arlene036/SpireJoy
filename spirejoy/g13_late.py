"""Secondary trial chosen from fixed menus. One frozen actor and a larger late projection."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g5_eval import paired
from g7_eval import evaluate
from g9_collect import ROLES, digest, read, weights, write
from g10_pairs import first_change
from g11_eval import wait_for
from g13_run import ARMS, BIN, OUT, TEST, config, lock, play
from g13_use import collect

KEY = "late"
ACTOR = ARMS["paired"]
DEST = Path("results/graph13-late.json")
SCALE = 4.0


def relation():
    r = config("paired")
    r["scale"] *= SCALE
    return r


def setup():
    folder = OUT / KEY
    folder.mkdir(exist_ok=True)
    write(folder / "relation.json", relation())
    info = {
        "parent": digest(OUT / "protocol.json"),
        "reference": digest(Path("results/graph13-dose.json")),
        "model": list(map(digest, weights(ACTOR))),
        "head": digest(folder / "relation.json"),
        "source": digest(Path(__file__)),
        "runner": digest(BIN),
        "factor": SCALE,
        "arm": KEY,
        "panel": TEST,
    }
    write(folder / "lock.json", info)
    return info


def run(workers):
    if KEY in ARMS:
        raise ValueError("conflict")
    setup()
    ARMS[KEY] = ACTOR
    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(play, [(KEY, h, s) for s in TEST for h in ROLES]))
    finally:
        del ARMS[KEY]
    setup()


def evaluate_extra():
    ref = json.loads(Path("results/graph12.json").read_text())["community"]
    seeds = TEST[::2] + TEST[1::2]
    cells, rows, stats = {}, {}, {}
    for k in (KEY, "paired", "off", "up", "binary"):
        for h in ROLES:
            for s in seeds:
                wait_for(OUT / k / f"{h}-{s}.gz")
        folder, r = (OUT / k, relation()) if k == KEY else (lock(k), config(k))
        cells[k], rows[k] = evaluate(k, ref, panel=(folder, r, seeds))
    for k in ("paired", "off", "up", "binary"):
        changes = stats[k] = {}
        for h in [*ROLES, "all"]:
            heroes = ROLES if h == "all" else [h]
            delta = paired({"test": rows[KEY], "plain": rows[k]}, heroes, seeds)[
                "test-plain"
            ]
            if not np.isfinite(delta).all():
                raise ValueError("invalid interval")
            changes[h] = {"delta": delta}
            if h != "all" and k != "binary":
                changes[h]["first"] = sum(
                    first_change(
                        read(OUT / KEY / f"{h}-{s}.gz")[0],
                        read(OUT / k / f"{h}-{s}.gz")[0],
                    )
                    is not None
                    for s in seeds
                )
    use = collect([KEY])[0][KEY]
    write(DEST, {"setup": setup(), "cells": cells, "comparisons": stats, "use": use})


if __name__ == "__main__":
    run(int(sys.argv[1]))
    evaluate_extra()
