"""Fresh paired test of the update objective after inspecting primary failures."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS
from g48_data import OUT, PARENT, SPLIT, TEST
from g48_eval import lock, replay
from g48_play import ARMS
from v8_collect import digest

EXTRA = [
    s + i for s in (138420000, 138610000, 138810000, 138970000) for i in range(250)
]
NAMES = ("parent48", "combat48", "trust48")


def install():
    a = (PARENT, "trust", False, False, None, 1.0)
    if ARMS.setdefault("trust48", a) != a:
        raise ValueError("incorrect arm")


def study(name, workers):
    jobs = [(name, h, s) for s in EXTRA for h in HEROES]
    header = {**lock(name), "study": digest(Path("g48_followup.py"))}
    file = OUT / (name + ".extra.jsonl")
    if not file.exists():
        tmp = file.with_suffix(".partial")
        with tmp.open("w") as f, ThreadPoolExecutor(workers) as pool:
            print(encode(header), file=f)
            for i, row in enumerate(pool.map(replay, jobs), 1):
                print(encode(row), file=f)
                if i % 500 == 0:
                    print(name, i, flush=True)
        tmp.replace(file)
    with file.open() as f:
        if json.loads(next(f)) != header:
            raise ValueError("stale repeat")
        rows = list(map(json.loads, f))
    if [(name, r["hero"], r["opening"]) for r in rows] != jobs:
        raise ValueError("invalid openings")
    return {h: [r for r in rows if r["hero"] == h] for h in HEROES}


def main():
    install()
    if (
        len(set(EXTRA)) != 1000
        or set(EXTRA).intersection(TEST)
        or any(set(EXTRA).intersection(range(s, s + n)) for s, n in SPLIT.values())
    ):
        raise ValueError("overlap")
    vocab = load_vocab()
    games = {k: study(k, int(sys.argv[1])) for k in NAMES}
    t = json.loads((OUT / "trust/training.json").read_text())
    if t["source"]["manifest"] != digest(OUT / "train/complete.json"):
        raise ValueError("incorrect training")
    report = {
        "training": t,
        "locks": {k: lock(k) for k in NAMES},
        "data": {k: digest(OUT / (k + ".extra.jsonl")) for k in NAMES},
        "cells": {
            k: {h: cell(rs, vocab) for h, rs in by.items()} for k, by in games.items()
        },
        "receipts": {
            k: {
                h: {
                    **receipts(rs),
                    "resource": sum((Counter(r["resource48"]) for r in rs), Counter()),
                }
                for h, rs in by.items()
            }
            for k, by in games.items()
        },
        "paired": {
            a + "-" + b: {
                h: contrast(games[a][h], games[b][h], METRICS) for h in HEROES
            }
            for a, b in (
                ("trust48", "parent48"),
                ("combat48", "parent48"),
                ("trust48", "combat48"),
            )
        },
    }
    Path("results/graph48-followup.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
