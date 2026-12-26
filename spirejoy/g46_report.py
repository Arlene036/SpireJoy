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
from g46_data import OUT, TEST
from g46_eval import file, lock, read
from g46_play import ARMS, HEADS
from g46_probes import probes
from v8_collect import digest


def validate():
    split = [set(TEST), set(OLD_TEST), set(previous), set(earlier)] + [
        set(range(s, s + n)) for s, n in [*SPLIT.values(), *SPLITS.values()]
    ]
    if (
        len(TEST) != len(set(TEST))
        or len(TEST) != 1000
        or sum(map(len, split)) != len(set.union(*split))
    ):
        raise ValueError("non-independent openings")
    items = {}
    for k in ("win", "replay", "swap", "blind", "blend", "finish"):
        root = HEADS[k]
        r = json.loads((root / "training.json").read_text())
        if (
            r["study"] != k
            or r["model"] != digest(root / "model.json")
            or len(r["loss"]) != 20
            or not all(math.isfinite(x) for x in r["loss"])
            or any(digest(Path(f)) != v for f, v in r["files"].items())
        ):
            raise ValueError("inconsistent arm")
        if k != "finish" and (
            r["source"]["paired"] != digest(OUT / "train/complete.json")
            or r["source"]["manifest"] != digest(folder("train") / "complete.json")
        ):
            raise ValueError("different inputs")
        items[k] = r
    if len(
        {encode(x["source"]) for k, x in items.items() if k != "finish"}
    ) != 1 or items["replay"]["model"] != digest(HEADS["original"] / "model.json"):
        raise ValueError("original policy not reproduced")
    if items["win"]["pairs"] or any(
        json.loads((HEADS["win"] / "model.json").read_text())["out"]
    ):
        raise ValueError("win comparator needs independent replay")
    return items


def diff(a, b):
    rows = []
    for x, y in zip(a, b, strict=True):
        if x["opening"] != y["opening"]:
            raise ValueError("unmatched combat starts")
        rows.append({"opening": x["opening"], **{k: x[k] - y[k] for k in METRICS}})
    return rows


def interaction(games, h):
    updated = diff(games["paired46"][h], games["control46"][h])
    original = diff(games["newOld46"][h], games["oldBoth46"][h])
    return contrast(updated, original, METRICS)


def stages(rows):
    counts = Counter()
    for r in rows:
        if r["cap"]:
            counts["cap"] += 1
        elif not r["met_boss"]:
            counts["before_boss"] += 1
        elif not r["act1"]:
            counts["first_boss_loss"] += 1
        elif not r["reached2boss"]:
            counts["before_second_boss"] += 1
        elif not r["act2"]:
            counts["second_boss_loss"] += 1
        elif not r["won"]:
            counts["later_loss"] += 1
        else:
            counts["win"] += 1
    if sum(counts.values()) != len(rows) or (
        not counts["cap"]
        and counts["before_boss"] + counts["first_boss_loss"]
        != sum(not r["act1"] for r in rows)
    ):
        raise ValueError("inconsistent stage classification")
    return counts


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
    pairs = [("paired46", k) for k in games if k != "paired46"] + [
        ("newOld46", "oldBoth46"),
        ("strict46", "joy46"),
        ("control46", "oldBoth46"),
        ("finish46", "finishControl46"),
        ("finishControl46", "control46"),
        ("blend46", "control46"),
        ("control46", "start46"),
        ("strict46", "win46"),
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
        "stages": {
            k: {h: stages(rows) for h, rows in group.items()}
            for k, group in games.items()
        },
        "paired": paired,
        "interaction": {h: interaction(games, h) for h in HEROES},
        "draft_flips": {
            k: {h: graph_effect(games[k][h], games["paired46"][h]) for h in HEROES}
            for k in (
                "off46",
                "control46",
                "start46",
                "blind46",
                "blend46",
                "prior46",
                "heavy46",
            )
        },
        "receipts": marks,
    }
    Path("results/graph46.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
