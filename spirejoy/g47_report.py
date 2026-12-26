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
from g44_data import SPLITS, folder
from g44_data import TEST as previous
from g44_report import METRICS, graph_effect
from g45_data import SPLIT
from g45_data import TEST as earlier
from g46_data import OUT as OLD
from g46_data import TEST as LAST
from g46_report import diff, stages
from g47_data import OUT
from g47_data import SPLIT as SPLIT47
from g47_eval import ORIGINAL, PRIMARY, REPLICATION, TEST, file, lock, read
from g47_play import ARMS
from g47_probes import install
from v8_collect import digest

BOSS_CHECK = (
    ("boss47", "parent47"),
    ("joint47", "draft47"),
    ("clear47", "draft47"),
    ("carry47", "rank47"),
)
GRAPH_CHECK = (
    ("joint47", "off47"),
    ("unit47", "off47"),
    ("heavy47", "off47"),
    ("carry47", "carryOff47"),
    ("carryUnit47", "carryOff47"),
    ("carryHeavy47", "carryOff47"),
    ("draft47", "gate47"),
    ("rank47", "parent47"),
    ("gate47", "parent47"),
)
EXTRA = (
    ("strict47", "joy47"),
    ("strict47", "win47"),
    ("joint47", "clear47"),
    ("joint47", "boss47"),
    ("joint47", "carry47"),
    ("carry47", "boss47"),
    ("cool47", "joint47"),
    ("carryCool47", "carry47"),
    ("cool47", "coolBase47"),
    ("carryCool47", "coolBase47"),
    ("gate47", "rank47"),
)


def validate():
    split = [
        set(PRIMARY),
        set(REPLICATION),
        set(LAST),
        set(OLD_TEST),
        set(previous),
        set(earlier),
    ] + [
        set(range(s, s + n))
        for s, n in [*SPLIT.values(), *SPLITS.values(), *SPLIT47.values()]
    ]
    if (
        len(TEST) != len(set(TEST))
        or len(TEST) != 1000
        or sum(map(len, split)) != len(set.union(*split))
    ):
        raise ValueError("non-independent openings")
    items = {}
    for k in ("rank", "gate", "boss", "clear"):
        root = OUT / k
        r = json.loads((root / "training.json").read_text())
        draft = k in ("rank", "gate")
        if (
            r["name"] != k
            or digest(root / "model.json") != r["model"]
            or len(r["history"]) != 20
            or any(not math.isfinite(x) for pair in r["history"] for x in pair)
            or any(digest(Path(f)) != v for f, v in r["files"].items())
        ):
            raise ValueError("head or training changed")
        if r["source"]["manifest"] != digest(
            (folder("train") if draft else OUT / "train") / "complete.json"
        ):
            raise ValueError("wrong training split")
        if draft and r["source"]["paired"] != digest(OLD / "train/complete.json"):
            raise ValueError("wrong combat labels")
        items[k] = r
    return items


def boss_check(a, b):
    c = Counter()
    for x, y in zip(a, b, strict=True):
        if any(x[k] != y[k] for k in ("opening", "pre_boss47", "met_boss")):
            raise ValueError("unmatched opening through first boss")
        if not x["met_boss"]:
            if x != y:
                raise ValueError("changed without reaching first boss")
            continue
        c["n"] += 1
        c["gain"] += int(x["act1"] and not y["act1"])
        c["loss"] += int(y["act1"] and not x["act1"])
    return c


def interaction(games, h):
    return contrast(
        diff(games["joint47"][h], games["draft47"][h]),
        diff(games["boss47"][h], games["parent47"][h]),
        METRICS,
    )


def main():
    install()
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
            *BOSS_CHECK,
            *GRAPH_CHECK,
            *EXTRA,
            *[(k, "parent47") for k in games if k != "parent47"],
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
        "interaction": {h: interaction(games, h) for h in HEROES},
        "prefix_checks": {
            a + "-" + b: {h: boss_check(games[a][h], games[b][h]) for h in HEROES}
            for a, b in BOSS_CHECK
        },
        "draft_flips": {
            a + "-" + b: {h: graph_effect(games[a][h], games[b][h]) for h in HEROES}
            for a, b in GRAPH_CHECK
        },
        "receipts": marks,
    }
    Path(
        "results/graph47-reproduced.json" if ORIGINAL else "results/graph47.json"
    ).write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
