"""Independent paired replication for first versus later actions in a turn."""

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
from g50_bank import BASE as OUT
from g50_bank import SPLIT, TEST
from g50_eval import lock, replay
from g50_play import ARMS
from v8_collect import digest

EXTRA = [
    s + i for s in (141100000, 141300000, 141500000, 141700000) for i in range(250)
]
NAMES = ("ref50", "sequence50", "first50", "mixed50")


def install():
    for key in ("first", "mixed"):
        a = (key, True, 1.0, 1.0)
        if ARMS.setdefault(key + "50", a) != a:
            raise ValueError("wrong configuration")


def study(name, workers):
    jobs = [(name, h, s) for s in EXTRA for h in HEROES]
    header = {**lock(name), "study": digest(Path("g50_followup.py"))}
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
    train = {
        key: json.loads((OUT / key / "training.json").read_text())
        for key in ("first", "mixed")
    }
    if (
        train["first"]["source"] != train["mixed"]["source"]
        or train["first"]["pairs"] != train["mixed"]["pairs"]
        or train["mixed"]["later"] != 4608
        or train["first"]["later"] != 0
    ):
        raise ValueError("unmatched programs")
    report = {
        "training": train,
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
                ("mixed50", "first50"),
                ("mixed50", "sequence50"),
                ("first50", "sequence50"),
                ("sequence50", "ref50"),
                ("mixed50", "ref50"),
                ("first50", "ref50"),
            )
        },
    }
    Path("results/graph50-followup.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
