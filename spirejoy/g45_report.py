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
from g45_data import OUT, SPLIT, TEST
from g45_eval import file, lock, read
from g45_play import ARMS
from g45_scale import probes
from v8_collect import digest


def validate():
    split = [set(TEST), set(OLD_TEST), set(previous)] + [
        set(range(s, s + n)) for s, n in [*SPLIT.values(), *SPLITS.values()]
    ]
    if (
        len(TEST) != len(set(TEST))
        or len(TEST) != 1000
        or sum(map(len, split)) != len(set.union(*split))
    ):
        raise ValueError("non-independent openings")
    items = {}
    for keys, p in [
        (("tactical", "mixed", "relative", "clear"), OUT / "train"),
        (("direct", "blind", "shift"), folder("train")),
    ]:
        for k in keys:
            r = json.loads((OUT / k / "training.json").read_text())
            if (
                r["source"]["manifest"] != digest(p / "complete.json")
                or r["name"] != k
                or len(r["loss"]) != 20
                or not all(math.isfinite(x) for x in r["loss"])
            ):
                raise ValueError("inconsistent training")
            items[k] = r
        if len({encode(items[k]["source"]) for k in keys}) != 1:
            raise ValueError("unmatched sources")
    return items


def main():
    probes()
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
    pairs = [(a, "parent45") for a in games if a != "parent45"] + [
        *(
            ("joint45", k)
            for k in (
                "turn45",
                "draft45",
                "off45",
                "combinedBlind45",
                "heavy45",
                "zeroInput45",
                "win45",
            )
        ),
        *(("turn45", k) for k in ("mixed45", "relative45", "clear45")),
        ("zeroInput45", "off45"),
        ("draft45", "blind45"),
        ("draft45", "shift45"),
        ("strict45", "joy45"),
        ("strict45", "win45"),
    ]
    paired = {
        a + "-" + b: {h: contrast(games[a][h], games[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    report = {
        "train": train,
        "locks": {k: lock(k) for k in ARMS},
        "data": {k: digest(file(k)) for k in ARMS},
        "cells": cells,
        "paired": paired,
        "graph_flips": {
            k: {h: graph_effect(games[k][h], games["joint45"][h]) for h in HEROES}
            for k in ("off45", "combinedBlind45", "heavy45", "zeroInput45")
        },
        "receipts": marks,
    }
    Path("results/graph45.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
