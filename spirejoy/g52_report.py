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
from g52_eval import file, read
from g52_more import EXTRA, header
from g52_more import read as extra_read
from g52_play import ARMS, BASE, TEST, lock
from v8_collect import digest

MATCHES = [
    ("split52", "off52"),
    ("heavy52", "off52"),
    ("tuned52", "tunedoff52"),
    ("fixed52", "fixedflat52"),
    ("fixed52", "combat52"),
]
CONTRASTS = [
    *MATCHES,
    ("equal52", "split52"),
    ("combat52", "pre51"),
    ("split52", "flat52"),
    ("split52", "combat52"),
    ("tuned52", "split52"),
    ("tuned52", "two51"),
    ("two51", "pre51"),
    ("two51", "victory51"),
    ("probe52", "combat52"),
    ("search52", "split52"),
    ("tunedplan52", "tuned52"),
    ("search52", "probe52"),
    ("route52", "search52"),
]


def load(key):
    return extra_read(key) if key in EXTRA else read(key)


def main():
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(144300000 <= s < 145000000 for s in TEST)
    ):
        raise ValueError("wrong split")
    vocab = load_vocab()
    summary = {}
    data = {}
    for k in [*ARMS, *EXTRA]:
        by = load(k)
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
        for k in ("combat", "split", "flat", "tuned", "equal")
    }
    log = training["tuned"]["history"]
    if (
        training["split"]["source"] != training["flat"]["source"]
        or training["combat"]["tensor"] != training["split"]["source"]["warm"]
        or log[0]["start"] != training["split"]["weights"]
        or [x["step"] for x in log] != list(range(1, 65))
        or max(x["maxerr"] for x in log) > 5e-4
    ):
        raise ValueError("different training runs")
    report = {
        "cells": summary,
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
        "locks": {k: (header(k) if k in EXTRA else lock(k)) for k in data},
        "files": {k: digest(file(k)) for k in data},
        "audit": digest(Path("results/graph52-audit.json")),
        "training": training,
        "fresh": ppo(),
    }
    Path("results/graph52.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
