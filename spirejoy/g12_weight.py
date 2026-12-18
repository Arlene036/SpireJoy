"""Exploratory frozen-model deployment test. Keep this panel separate from the original trial."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g5_eval import paired
from g6_eval import COLS
from g7_eval import evaluate
from g7_run import audit
from g9_collect import ROLES, digest, read, weights, write
from g10_pairs import first_change
from g11_eval import wait_for
from g12_run import ARMS, BIN, OUT, TEST, WORK
from g12_run import config as policy

SCALES = {"double": 2.0}
DEST = Path("results/graph12-weight.json")
ACTOR = ARMS["joint"]


def config(k):
    r = policy("joint")
    for field in ("scale", "gain"):
        r[field] *= SCALES[k]
    return r


def lock(k):
    dst = OUT / k
    dst.mkdir(exist_ok=True, parents=True)
    head = dst / "relation.json"
    write(head, config(k))
    write(
        dst / "lock.json",
        {
            "actors": list(map(digest, weights(ACTOR))),
            "sim": digest(BIN),
            "head": digest(head),
            "starts": TEST,
            "graph": digest(WORK / "examples/solo.json"),
            "T": 1,
        },
    )
    return dst


def play(job):
    k, h, s = job
    path = OUT / k
    dst = path / f"{h}-{s}.gz"
    if not dst.exists():
        a, b, d = weights(ACTOR)
        raw = subprocess.check_output(
            [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
            env=dict(os.environ, SPIRE_RELATION=str(path / "relation.json")),
        )
        g = json.loads(raw)
        audit(g, config(k))
        if g.get("cap") and g["won"]:
            raise ValueError("capped win")
        tmp = dst.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
        tmp.replace(dst)
    else:
        audit(read(dst)[0], config(k))
    print(k, h, s, flush=True)


def main(jobs):
    for k in SCALES:
        lock(k)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(play, [(k, h, s) for s in TEST for k in SCALES for h in ROLES]))
    ref = json.loads(Path("results/graph11.json").read_text())["community"]
    seeds = TEST[::2] + TEST[1::2]
    cells, rows, report = {}, {}, {}
    for k in SCALES:
        cells[k], rows[k] = evaluate(k, ref, panel=(lock(k), config(k), seeds))
    for k in ("joint", "off", "win"):
        for h in ROLES:
            for s in seeds:
                wait_for(OUT / k / f"{h}-{s}.gz")
        cells[k], rows[k] = evaluate(k, ref, panel=(OUT / k, policy(k), seeds))
    for a, b in (
        ("joint", "off"),
        ("double", "joint"),
        ("double", "off"),
        ("double", "win"),
    ):
        entry = report[a + "-" + b] = {}
        for h in [*ROLES, "all"]:
            heroes = ROLES if h == "all" else [h]
            metrics = paired({"test": rows[a], "plain": rows[b]}, heroes, seeds)[
                "test-plain"
            ]
            if not np.isfinite(metrics).all():
                raise ValueError("undefined paired metric")
            item = entry[h] = {"delta": metrics}
            if b != "win" and h != "all":
                item["divergent_runs"] = sum(
                    first_change(
                        read(OUT / a / f"{h}-{s}.gz")[0],
                        read(OUT / b / f"{h}-{s}.gz")[0],
                    )
                    is not None
                    for s in seeds
                )
    write(
        DEST,
        {
            "panel": TEST,
            "multipliers": SCALES,
            "actor": ACTOR,
            "paired": report,
            "columns": COLS,
            "cells": cells,
        },
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
