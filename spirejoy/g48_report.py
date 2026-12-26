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
from g46_data import OUT as OLD
from g46_data import TEST as LAST
from g46_report import stages
from g47_data import SPLIT as SPLIT47
from g47_eval import PRIMARY, REPLICATION
from g48_data import OUT, TEST
from g48_data import SPLIT as NEW
from g48_eval import file, lock, read
from g48_play import ARMS
from v8_collect import digest

GRAPH_CHECK = (
    ("accept48", "parent48"),
    ("joint48", "noGate48"),
    ("joint48", "off48"),
    ("heavy48", "off48"),
)
EXTRA = (
    ("strict48", "joy48"),
    ("strict48", "win48"),
    ("joint48", "near48"),
    ("joint48", "combat48"),
    ("short48", "combat48"),
    ("cold48", "coldRef48"),
    ("cold48", "joint48"),
    ("near48", "route48"),
)


def validate():
    split = [
        set(TEST),
        set(PRIMARY),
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
            *NEW.values(),
        ]
    ]
    if (
        len(TEST) != len(set(TEST))
        or len(TEST) != 1000
        or sum(map(len, split)) != len(set.union(*split))
    ):
        raise ValueError("non-independent openings")
    items = {}
    for k in ("build", "long", "short", "accept"):
        root = OUT / k
        r = json.loads((root / "training.json").read_text())
        draft = k == "accept"
        if (
            r["name"] != k
            or digest(root / "model.json") != r["model"]
            or len(r["history"]) != 20
            or any(not math.isfinite(x) for x in r["history"])
            or any(digest(Path(f)) != v for f, v in r["files"].items())
        ):
            raise ValueError("head or training changed")
        if not draft and r["source"]["manifest"] != digest(OUT / "train/complete.json"):
            raise ValueError("wrong training split")
        if draft and r["source"]["paired"] != digest(OLD / "train/complete.json"):
            raise ValueError("wrong combat labels")
        items[k] = r
    return items


def main():
    train = validate()
    games = {k: read(k) for k in ARMS}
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
            *[(k, "parent48") for k in games if k != "parent48"],
        }
    )
    paired = {
        a + "-" + b: {h: contrast(games[a][h], games[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    report = {
        "train": train,
        "locks": {k: lock(k) for k in ARMS},
        "data": {k: digest(file(k)) for k in ARMS},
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
    Path("results/graph48.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
