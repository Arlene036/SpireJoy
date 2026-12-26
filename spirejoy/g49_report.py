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
from g47_report import boss_check
from g48_data import SPLIT as OLD48
from g48_data import TEST as PRIOR
from g48_followup import EXTRA as REPEAT48
from g49_bank import BANK, BASE, TEST, bank
from g49_dose import EXTRA as DOSE
from g49_dose import install
from g49_eval import file, lock, read
from g49_play import ARMS
from g49_pre import pretraining
from v8_collect import digest

BOSS_CHECK = [
    ("once49", "ref49"),
    ("boss49", "ref49"),
    ("turn49", "ref49"),
    ("joint49", "draft49"),
]
GRAPH_CHECK = [
    ("joint49", "blind49"),
    ("loud49", "blind49"),
    ("draft49", "ref49"),
    ("joint49", "turn49"),
    *[(k, "blind49") for k in DOSE],
]
EXTRA = [
    ("joint49", "early49"),
    ("joint49", "two49"),
    ("two49", "joy49"),
    ("boss49", "once49"),
    ("turn49", "boss49"),
    ("turn49", "all49"),
    ("strong49", "joint49"),
    ("strict49", "win49"),
    ("strict49", "pre49"),
    ("pre49", "win49"),
]


def screen(tag):
    rows = bank(tag)
    out = {}
    for h in HEROES:
        cohort = [r for r in rows if r[1] == h]
        out[h] = dict(
            n=len(cohort),
            wins=sum(r[3] for r in cohort),
            caps=sum(r[5] for r in cohort),
            **{
                f"fight{act}": sum(any(v[1] == act for v in r[4]) for r in cohort)
                for act in (1, 2, 3)
            },
        )
    return out


def validate():
    split = [
        set(TEST),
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
    for k in ("joy", "joint", "strict", "early"):
        r = json.loads((BASE / k / "training.json").read_text())
        if (
            r["name"] != k
            or len(r["history"]) != (6 if k == "joy" else 12)
            or any(
                not math.isfinite(x[v]) for x in r["history"] for v in ("turn", "draft")
            )
        ):
            raise ValueError("bad training log")
        items[k] = r
    if any(
        items[k]["history"][:6] != items["joy"]["history"] for k in ("joint", "strict")
    ):
        raise ValueError("pretraining changed")
    return items


def main():
    install()
    train = validate()
    games = {k: read(k) for k in ARMS}
    locks = {k: lock(k) for k in ARMS}
    with pretraining() as first:
        games[first] = read(first)
        locks[first] = lock(first)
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
            *[(k, "ref49") for k in games if k != "ref49"],
        }
    )
    paired = {
        a + "-" + b: {h: contrast(games[a][h], games[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    report = {
        "train": train,
        "dose_code": digest(Path("g49_dose.py")),
        "screen": {tag: screen(tag) for tag in BANK},
        "prefix_checks": {
            a + "-" + b: {h: boss_check(games[a][h], games[b][h]) for h in HEROES}
            for a, b in BOSS_CHECK
        },
        "locks": locks,
        "pre_code": digest(Path("g49_pre.py")),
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
    Path("results/graph49.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
