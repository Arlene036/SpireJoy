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
from g55_bank import BASE, TEST
from g55_eval import file, read
from g55_play import info, stamp
from g55_suite import ARMS
from v8_collect import digest

MATCHES = [("joint", "off"), ("full", "poff")]
CONTRASTS = [
    *MATCHES,
    ("strict", "win"),
    ("team", "raw"),
    ("return", "raw"),
    ("predict", "return"),
    ("joint", "predict"),
    ("joint", "return"),
    ("open", "joint"),
    ("rplan", "team"),
    ("pplan", "rplan"),
    ("full", "pplan"),
    ("full", "rplan"),
    ("oplan", "full"),
    ("full", "team"),
    ("full", "joint"),
    ("oplan", "open"),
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
        or not all(151100000 <= s < 151701000 for s in TEST)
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
    training = {k: info(k) for k in ("terminal", "predict", "joint", "open")}
    audit = json.loads(Path("results/graph55-audit.json").read_text())
    if any(
        v["source"] != training["terminal"]["source"]
        or v["steps"] != 320
        or audit["model"][k] != digest(BASE / k / "training.json")
        for k, v in training.items()
    ):
        raise ValueError("unmatched training or predictions")
    for group, lock in audit["files"].items():
        if digest(BASE / group / "complete.json") != lock:
            raise ValueError("mismatched panel")
    report = {
        "cells": summary,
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
        "audit": digest(Path("results/graph55-audit.json")),
        "training": training,
        "fresh": ppo(),
    }
    Path("results/graph55.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
