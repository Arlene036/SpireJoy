"""Summarize paired A10 games and check all policy and provenance boundaries."""

import json
import math
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_design import TEST as OLD_TEST
from g43_report import receipts
from g44_data import SPLITS
from g44_data import TEST as previous
from g44_report import METRICS, graph_effect
from g45_data import SPLIT
from g45_data import TEST as earlier
from g46_data import TEST as LAST
from g46_report import stages
from g47_data import SPLIT as SPLIT47
from g47_eval import PRIMARY, REPLICATION
from g48_data import SPLIT as OLD48
from g48_data import TEST as PRIOR
from g48_followup import EXTRA as REPEAT48
from g49_bank import BANK
from g49_bank import TEST as PRIOR49
from g49_followup import EXTRA as REPEAT49
from g50_bank import BASE, TEST, counts, path, tasks
from g50_bank import SPLIT as SPLIT50
from g50_data import jobs
from g50_eval import file, lock, read
from g50_play import ARMS
from v8_collect import digest

GRAPH_CHECK = [
    ("sequence50", "blind50"),
    ("heavy50", "blind50"),
    ("sequence50", "turn50"),
]
EXTRA = [
    ("strict50", "win50"),
    ("reach50", "control50"),
    ("local50", "reach50"),
    ("sequence50", "reach50"),
    ("scale50", "sequence50"),
    ("boost50", "reach50"),
]


def screen(tag):
    return counts([json.loads(path(t).read_text()) for t in tasks(tag)])


def restarts():
    rows = [json.loads(p.read_text()) for p in jobs()]
    out = {}
    for h in HEROES:
        rs = [r for r in rows if r["hero"] == h]
        out[h] = {
            "n": len(rs),
            "trials": sum(len(r["trials"]) for r in rs),
            "better": sum(r["changed"] for r in rs),
            "third": sum(any(b[1] == 3 for b in r["summary"][2]) for r in rs),
            "boss": sum(
                any(b[1] == 3 and b[2] == "boss" for b in r["summary"][2]) for r in rs
            ),
            "wins": sum(r["summary"][1] for r in rs),
            "trial_wins": sum(x[4] for r in rs for x in r["trials"]),
            "caps": sum(x[5] for r in rs for x in r["trials"]),
        }
    return out


def validate():
    split = [
        set(TEST),
        set(PRIOR49),
        set(REPEAT49),
        set(PRIMARY),
        set(PRIOR),
        set(REPEAT48),
        set(REPLICATION),
        set(LAST),
        set(OLD_TEST),
        set(previous),
        set(earlier),
    ] + [
        set(range(s, s + n))
        for s, n in [
            *SPLIT.values(),
            *SPLITS.values(),
            *SPLIT47.values(),
            *BANK.values(),
            *SPLIT50.values(),
            *OLD48.values(),
        ]
    ]
    if (
        len(TEST) != len(set(TEST))
        or len(TEST) != 1000
        or sum(map(len, split)) != len(set.union(*split))
    ):
        raise ValueError("non-independent openings")
    items = {}
    for k in ("local", "control", "sequence", "reach"):
        r = json.loads((BASE / k / "training.json").read_text())
        if (
            r["name"] != k
            or len(r["history"]) != 8
            or any(
                len(pair) != 2 or not all(map(math.isfinite, pair))
                for pair in r["history"]
            )
        ):
            raise ValueError("training schedule")
        if any(digest(Path(name)) != value for name, value in r["files"].items()):
            raise ValueError("training source changed")
        items[k] = r
    if len({v["source"]["initial"] for v in items.values()}) != 1:
        raise ValueError("different initialization")
    return items


def main():
    train = validate()
    games = {k: read(k) for k in ARMS}
    locks = {k: lock(k) for k in ARMS}
    vocab = load_vocab()
    cells = {
        k: {h: cell(rows, vocab) for h, rows in by.items()} for k, by in games.items()
    }
    marks = {
        k: {
            h: {
                **receipts(rows),
                "resource": sum((Counter(r["resource48"]) for r in rows), Counter()),
                "discard_windows": sum(
                    (Counter(r["choices44"]) for r in rows), Counter()
                ),
            }
            for h, rows in by.items()
        }
        for k, by in games.items()
    }
    pairs = sorted(
        {
            *GRAPH_CHECK,
            *EXTRA,
            *[(k, "ref50") for k in games if k != "ref50"],
        }
    )
    paired = {
        a + "-" + b: {h: contrast(games[a][h], games[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    report = {
        "train": train,
        "screen": {tag: screen(tag) for tag in SPLIT50},
        "restarts": restarts(),
        "locks": locks,
        "data": {k: digest(file(k)) for k in games},
        "cells": cells,
        "stages": {
            k: {h: stages(rows) for h, rows in group.items()}
            for k, group in games.items()
        },
        "paired": paired,
        "draft_flips": {
            a + "-" + b: {h: graph_effect(games[a][h], games[b][h]) for h in HEROES}
            for a, b in GRAPH_CHECK
        },
        "receipts": marks,
    }
    Path("results/graph50.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
