"""Lock the three primary arms and a disjoint panel before any outcomes."""

import argparse
import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g5_eval import CELLS, GRAPH, PACKAGE, evaluate, paired
from g5_run import BIN, EVAL, OUT, ROLES, TRAIN, audit, digest, read, weights, write

SEEDS = list(range(98472000, 98472012)) + list(range(98566000, 98566012))
TEST = OUT / "replication"
ARMS = ("w", "plain", "both")


def manifest():
    if set(SEEDS) & (set(TRAIN) | set(EVAL)) or len(set(SEEDS)) != 24:
        raise ValueError("panel overlap")
    return {
        "sim": digest(BIN),
        "graph": digest(GRAPH),
        "scorer": digest(PACKAGE),
        "starts": SEEDS,
        "policies": {
            k: [*CELLS[k], list(map(digest, weights(CELLS[k][0])))] for k in ARMS
        },
    }


def episode(job):
    key, h, s = job
    label, mode = CELLS[key]
    f = TEST / key / f"{h}-{s}.gz"
    if f.exists():
        audit(read(f)[0], mode, False)
        return
    a, b, d = weights(label)
    raw = subprocess.check_output(
        [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_GUIDE=mode),
    )
    g = json.loads(raw)
    audit(g, mode, False)
    tmp = f.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(f)
    print(key, h, s, flush=True)


def main(jobs):
    for name in ARMS:
        (TEST / name).mkdir(parents=True, exist_ok=True)
    write(TEST / "lock.json", manifest())
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(episode, [(k, h, s) for s in SEEDS for h in ROLES for k in ARMS]))
    write(TEST / "lock.json", manifest())
    community = json.loads(Path("results/graph4.json").read_text())["community"]
    table, rows = {}, {}
    for k in ARMS:
        table[k], rows[k] = evaluate(*CELLS[k], TEST / k, False, community, SEEDS)
    write(
        Path("results/graph5-replication.json"),
        {
            "manifest": manifest(),
            "cells": table,
            "paired": paired(rows, ROLES, SEEDS),
            "columns": [
                "wins_per_start",
                "high_per_win",
                "high_per_start",
                "mean_return",
                "win_with_transfer_per_start",
            ],
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=4)
    main(cli.parse_args().jobs)
