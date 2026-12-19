"""Secondary inference-only dose check, held fixed actor and matched subset."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g6_eval import COLS
from g15_eval import differences, evaluate
from g16_run import (
    ARMS,
    BIN,
    EXTRA,
    OUT,
    ROLES,
    check,
    config,
    digest,
    read,
    weights,
    write,
)

DOSES = {"five": 5.0, "heavy": 7.0}
PAIRS = [
    ("five", "guide"),
    ("heavy", "guide"),
    ("strong", "five"),
    ("heavy", "off"),
    ("heavy", "five"),
]
BASE = OUT / "dose"


def plan():
    return {
        "weights": DOSES,
        "actor": list(map(digest, weights(ARMS["guide"]))),
        "panel": EXTRA,
        "script": digest(Path(__file__)),
        "plan": digest(OUT / "protocol.json"),
        "secondary": True,
    }


def relation(k):
    if k in DOSES:
        return {**config("guide"), "lambda": DOSES[k]}
    return config(k)


def play(job):
    k, h, s = job
    head = BASE / k / "relation.json"
    dst = head.parent / f"{h}-{s}.gz"
    r = json.loads(head.read_text())
    if dst.exists():
        check(read(dst)[0], r)
        return
    a, b, d = weights(ARMS["guide"])
    raw = subprocess.check_output(
        [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(head), VECLIB_MAXIMUM_THREADS="1"),
    )
    g = json.loads(raw)
    check(g, r)
    tmp = dst.with_suffix(".pending")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(dst)
    print(k, h, s, g["won"], flush=True)


def run(workers):
    BASE.mkdir(exist_ok=True)
    write(BASE / "plan.json", plan())
    for k in DOSES:
        (BASE / k).mkdir(exist_ok=True)
        write(BASE / k / "relation.json", relation(k))
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(play, [(k, h, s) for s in EXTRA for k in DOSES for h in ROLES]))


def report():
    if json.loads((BASE / "plan.json").read_text()) != plan():
        raise ValueError("changed dose protocol")
    ref = json.loads(Path("results/graph15.json").read_text())["community"]
    cells, rows = {}, {}
    for k in (*DOSES, "guide", "strong", "off"):
        path = (BASE if k in DOSES else OUT / "test") / k
        if json.loads((path / "relation.json").read_text()) != relation(k):
            raise ValueError("changed graph scaling")
        cells[k], rows[k] = evaluate(k, ref, (path, relation(k), EXTRA))
    stats = {
        k: differences(rows, roles, pairs=PAIRS, panels=(EXTRA,))
        for k, roles in [("all", ROLES), *[(h, [h]) for h in ROLES]]
    }
    write(
        Path("results/graph16-dose.json"),
        {"cells": cells, "plan": plan(), "paired": stats, "paired_columns": COLS},
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
    report()
