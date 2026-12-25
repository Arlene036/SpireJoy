"""Re-evaluate the literal two-stage experiment on the new openings and common scorer."""

import json
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, MODELS, OUT, encode, identity
from g28_eval import POLICIES, contrast, lock, read, run
from g28_summary import METRICS, summarize27

STAGES = {"cold": "win", "warm": "pre", "two": "two", "joint": "joint"}


def register():
    locks = json.loads(Path("results/graph26.json").read_text())["locks"]
    if locks["win"]["model"] != locks["initial"]["model"]:
        raise ValueError("changed random control")
    for name, k in STAGES.items():
        folder = OUT / MODELS[k]
        if identity(folder) != locks[k]["model"]:
            raise ValueError("unexpected checkpoint")
        POLICIES[name] = folder


def report():
    register()
    for name in STAGES:
        run(name, 7)
    rows = {k: read(k) for k in STAGES}
    vocab = load_vocab()
    result = {
        "locks": {k: lock(k) for k in rows},
        "cells": {
            k: {h: summarize27(r, vocab) for h, r in groups.items()}
            for k, groups in rows.items()
        },
        "paired": {
            a + "-" + b: {h: contrast(rows[a][h], rows[b][h], METRICS) for h in HEROES}
            for a, b in (("two", "joint"), ("two", "warm"), ("warm", "cold"))
        },
    }
    Path("results/graph28-stages.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    report()
