"""All-joy control from the exact random initialization of the two-stage policy."""

import json
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, OUT, encode, identity
from g28_eval import POLICIES, contrast, lock, read, run
from g28_stages import register
from g28_summary import METRICS, summarize27
from v8_collect import digest


def register_joy():
    register()
    folder = OUT / "joy28"
    parent = OUT / "two"
    metadata = json.loads((folder / "protocol.json").read_text())
    expected = json.loads((parent / "protocol.json").read_text())
    expected["args"].update(label="joy28", switch=32)
    rows = list(map(json.loads, (folder / "updates.jsonl").read_text().splitlines()))
    paired = list(map(json.loads, (parent / "updates.jsonl").read_text().splitlines()))
    if (
        metadata != expected
        or any(digest(Path(k)) != v for k, v in metadata["source"].items())
        or identity(folder / "init") != metadata["init"]
        or len(rows) != 32
        or any(r["phase"] != "pretrain" for r in rows)
        or identity(folder / "final")
        != json.loads((folder / "complete.json").read_text())
    ):
        raise ValueError("unmatched all-joy run")
    POLICIES["joy"] = folder / "final"
    return {
        "start": metadata["init"],
        "steps": len(rows),
        "wins": sum(r["wins"] for r in rows),
        "matched_first_16": sum(
            r["start"] == s["start"]
            for r, s in zip(rows[:16], paired[:16], strict=True)
        ),
        "matched_midpoint": rows[16]["start"] == identity(parent / "pre"),
        "maxerr": max(r.get("logit_error", 0) for r in rows),
    }


def report():
    audit = register_joy()
    run("joy", 5)
    data = read("joy")
    vocab = load_vocab()
    pairs = {}
    for key in ("two", "joint", "warm"):
        old = read(key)
        pairs[key + "-joy"] = {h: contrast(old[h], data[h], METRICS) for h in HEROES}
    result = {
        "locks": {"joy": lock("joy")},
        "training": audit,
        "cells": {"joy": {h: summarize27(data[h], vocab) for h in HEROES}},
        "paired": pairs,
    }
    Path("results/graph28-joy.json").write_text(encode(result) + "\n")
    print(audit)


if __name__ == "__main__":
    report()
