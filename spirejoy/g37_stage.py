"""Evaluate the joy-only checkpoint on the same held-out starts as its descendants."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g35_report import load_vocab
from g35_strict import MODELS
from g37_design import OUT, TEST
from g37_eval import METRICS, POLICIES, lock, read, replay
from g37_report import cell, save
from v8_collect import digest

ACTOR = MODELS["pretrain"]


def lineage():
    check = json.loads(Path("results/graph35-fresh.json").read_text())["models"][
        "pretrain"
    ]
    if identity(ACTOR) != check:
        raise ValueError("wrong stage")
    return {"model": check, "software": lock("pre"), "script": digest(Path(__file__))}


def stage_one(workers):
    path = OUT / "joy.json"
    header = lineage()
    if path.exists():
        data = json.loads(path.read_text())
        if data["check"] != header:
            raise ValueError("mismatched evaluation")
        result = data["rows"]
    else:
        # Use replay's standard mapper with a temporary entry in this process.
        POLICIES["joy"] = ACTOR
        try:
            with ThreadPoolExecutor(workers) as pool:
                result = {
                    h: list(pool.map(replay, [("joy", h, s) for s in TEST]))
                    for h in HEROES
                }
        finally:
            del POLICIES["joy"]
        if header != lineage():
            raise ValueError("export changed")
        path.write_text(encode({"check": header, "rows": result}))
    if any(
        [(r["hero"], r["opening"]) for r in result[h]] != [(h, s) for s in TEST]
        for h in HEROES
    ):
        raise ValueError("unmatched roster")
    return result


def main(workers):
    scored = stage_one(workers)
    parent = read("pre")
    vocab = load_vocab()
    save(
        "-stage",
        {
            "check": lineage(),
            "cells": {h: cell(scored[h], vocab) for h in HEROES},
            "parent_minus_joy": {
                h: contrast(parent[h], scored[h], METRICS) for h in HEROES
            },
        },
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
