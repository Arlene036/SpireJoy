"""Summarize matched runs. Never treat missing wins as zero conditional highlights."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode
from g28_eval import contrast
from g39_report import cell
from g43_report import receipts
from g44_report import METRICS, graph_effect
from g46_report import stages
from g51_report import ppo
from g54_eval import file, read
from g54_play import ARMS, BASE, stamp
from g54_prefix import TEST
from v8_collect import digest

MATCHES = [("joint", "off")]
CONTRASTS = [
    *MATCHES,
    ("strict", "win"),
    ("team", "raw"),
    ("dual", "team"),
    ("single", "raw"),
    ("future", "single"),
    ("joint", "future"),
    ("guided", "dual"),
    ("full", "guided"),
    ("full", "dual"),
    ("full", "joint"),
    ("full", "team"),
    ("joint", "raw"),
]


def reach(rs):
    return {
        "first": sum(r["bosses3"] >= 1 for r in rs),
        "last": sum(r["bosses3"] >= 2 for r in rs),
        "caps": sum(r["cap"] for r in rs),
    }


def main():
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(149100000 <= s < 149701000 for s in TEST)
    ):
        raise ValueError("wrong split")
    vocab = load_vocab()
    summary = {}
    data = {}
    for k in ARMS:
        by = read(k)
        data[k] = by
        for rs in by.values():
            if len(rs) != 1000 or [r["opening"] for r in rs] != TEST:
                raise ValueError("incomplete panel")
        summary[k] = {h: cell(rs, vocab) for h, rs in by.items()}
        print(
            k,
            [(t["wins"], t["act1"], t["act2"], t["skip"]) for t in summary[k].values()],
            flush=True,
        )
    training = {
        k: json.loads((BASE / k / "training.json").read_text())
        for k in ("short", "long", "mixed")
    }
    fit = json.loads((BASE / "fit.json").read_text())
    if any(
        row["source"] != fit["source"] or row["steps"] != 384 or row["mode"] != k
        for k, row in training.items()
    ):
        raise ValueError("unmatched training")
    report = {
        "cells": summary,
        "fit": fit,
        "boss3": {k: {h: reach(rs) for h, rs in by.items()} for k, by in data.items()},
        "stages": {
            k: {h: stages(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "receipts": {
            k: {
                h: {
                    **receipts(rs),
                    "resource": sum((Counter(r["resource48"]) for r in rs), Counter()),
                    "discard_windows": sum(
                        (Counter(r["choices44"]) for r in rs), Counter()
                    ),
                }
                for h, rs in by.items()
            }
            for k, by in data.items()
        },
        "paired": {
            a + "-" + b: {h: contrast(data[a][h], data[b][h], METRICS) for h in HEROES}
            for a, b in CONTRASTS
        },
        "flips": {
            a + "-" + b: {h: graph_effect(data[a][h], data[b][h]) for h in HEROES}
            for a, b in MATCHES
        },
        "locks": {k: stamp(k) for k in data},
        "files": {k: digest(file(k)) for k in data},
        "audit": digest(Path("results/graph54-audit.json")),
        "training": training,
        "fresh": ppo(),
    }
    Path("results/graph54.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
