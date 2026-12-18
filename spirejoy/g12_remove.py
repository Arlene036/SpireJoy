"""After seeing the gain trial, switch off both graph inputs on its JoyRM actor."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g5_eval import paired
from g6_eval import COLS
from g7_eval import evaluate
from g9_collect import ROLES, digest, read, weights, write
from g10_pairs import first_change
from g12_boost import GROUP, experiment, validate
from g12_run import ARMS, OUT, TEST, config, play

DEST = Path("results/graph12-remove.json")
ACTOR = GROUP["boost"]
LABEL = "boff"


def head():
    with experiment():
        r = config("boost")
    return {**r, "scale": 0.0, "gain": 0.0}


def setup():
    plan, _ = validate()
    src = OUT / LABEL
    src.mkdir(exist_ok=True)
    f = src / "relation.json"
    write(f, head())
    lock = {
        "actors": list(map(digest, weights(ACTOR))),
        "plan": plan,
        "head": digest(f),
    }
    write(src / "lock.json", lock)
    return lock


def main(workers):
    manifest = setup()
    if LABEL in ARMS:
        raise ValueError("unexpected primary label")
    ARMS[LABEL] = ACTOR
    try:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(play, [(LABEL, h, s) for s in TEST for h in ROLES]))
    finally:
        del ARMS[LABEL]
    community = json.loads(Path("results/graph11.json").read_text())["community"]
    seeds = TEST[::2] + TEST[1::2]
    with experiment():
        a, x = evaluate(
            "boost", community, panel=(OUT / "boost", config("boost"), seeds)
        )
    b, y = evaluate(LABEL, community, panel=(OUT / LABEL, head(), seeds))
    freq = {
        h: sum(
            first_change(
                read(OUT / "boost" / f"{h}-{s}.gz")[0],
                read(OUT / LABEL / f"{h}-{s}.gz")[0],
            )
            is not None
            for s in TEST
        )
        for h in ROLES
    }
    diff = {
        h: paired({"test": x, "plain": y}, ROLES if h == "all" else [h], seeds)[
            "test-plain"
        ]
        for h in [*ROLES, "all"]
    }
    write(
        DEST,
        {
            "lock": manifest,
            "cells": {"boost": a, LABEL: b},
            "columns": COLS,
            "paired": diff,
            "changed": freq,
        },
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
