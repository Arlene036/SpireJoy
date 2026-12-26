"""Aggregate paired tests, verify all arms and separate exploration from confirmation."""

import json
import sys
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g34_cases import inspect as recheck
from g34_report import select, seq_cell, verified_run
from g34_sources import inspect as origins
from g35_design import ARMS, OUT, PRE, STEPS, TEST
from g35_eval import METRICS, POLICIES, RETEST, lock, read, run
from g35_menus import lock as panel_lock
from v8_collect import digest

CONTRASTS = (("full", "early"), ("dense", "full"), ("focus", "dense"))


def save(name, data):
    Path("results/graph35" + name + ".json").write_text(encode(data) + "\n")


def cell(rows, vocab):
    y = seq_cell(rows, vocab)
    y["means"].update({m: sum(x[m] for x in rows) / len(rows) for m in METRICS})
    y["settled"] = dict(sum((Counter(x["settled"]) for x in rows), Counter()))
    if (
        y["capped"]
        or abs(
            y["means"]["complete_j"] - y["means"]["extended"] - y["means"]["late_lift"]
        )
        > 1e-8
    ):
        raise ValueError("incomplete evaluation")
    return y


def history(k):
    from g35_train import hashes

    record = verified_run(k, OUT, PRE, STEPS, POLICIES, hashes())
    for b in record["blocks"]:
        e = Counter(b["extra"])
        if e["attempts"] != 4 * (e["elite"] + e["boss"]):
            raise ValueError("missing replay")
        for field in ("elite", "boss"):
            if not 0 <= e[field + "_distinct"] <= e[field + "_failed"] <= e[field]:
                raise ValueError("inconsistent loss counts")
            if e[field + "_enabled"] != (
                e[field + "_distinct"] if k in ("dense", "focus") else 0
            ):
                raise ValueError("wrong failure credit")
    return record


def summary(workers):
    vocab = load_vocab()
    training = {k: history(k) for k in ARMS}
    first = [
        json.loads((OUT / k / "history.jsonl").read_text().splitlines()[0])["cells"]
        for k in ARMS
    ]
    for v in first[1:]:
        if any(
            v[h][field] != first[0][h][field]
            for h in HEROES
            for field in v[h]
            if field != "joy"
        ):
            raise ValueError("different natural first batch")
    locks = {k: lock(k) for k in POLICIES}
    same = locks["pre"] == locks["win"]
    if same != all(b["steps"] == 0 for b in training["win"]["blocks"]):
        raise ValueError("incorrect control")
    raw = {k: read("pre" if k == "win" and same else k) for k in POLICIES}
    cells = {k: {h: cell(rows[h], vocab) for h in HEROES} for k, rows in raw.items()}
    paired = {
        l + "-" + r: {h: contrast(raw[l][h], raw[r][h], METRICS) for h in HEROES}
        for l, r in (*CONTRASTS, *[(k, "win") for k in ARMS if k != "win"])
    }
    for step in (32, STEPS):
        z = json.loads(Path(f"results/graph35-fixed{step}.json").read_text())
        if (
            z["step"] != step
            or z["inputs"] != panel_lock()
            or any(
                z["models"][k]
                != identity(PRE if k == "pre" else OUT / k / f"step{step}")
                for k in POLICIES
            )
        ):
            raise ValueError("mismatched fixed draft panel")
    for k in ARMS:
        print(
            k,
            [
                (h, x["wins"], x["act2"], x["act1"], round(x["means"]["complete_j"], 4))
                for h, x in cells[k].items()
            ],
            flush=True,
        )
    base = "win" if same else "pre"
    candidate = select(cells, same, ARMS)
    extra = {}
    chosen = base
    if candidate != base:
        if not set(RETEST).isdisjoint(TEST):
            raise ValueError("test overlap")
        for k in (base, candidate):
            run(k, workers, True)
            extra[k] = {h: cell(rows, vocab) for h, rows in read(k, True).items()}
        chosen = select({"pre": extra[base], **extra}, same, (candidate,))
    print("candidate", candidate, "retain", chosen, flush=True)
    a = {
        "n": len(TEST),
        "chosen": chosen,
        "candidate": candidate,
        "replication": extra,
        "win_equal_pre": same,
        "training": training,
        "locks": locks,
        "cells": cells,
        "paired": paired,
        "diagnostics": {
            key: digest(Path(f"results/graph35-{key}.json"))
            for key in ["fixed32", "fixed64", "challenge"]
        },
    }
    save("", a)


def supplemental(workers):
    a = json.loads(Path("results/graph35.json").read_text())
    for name, fun in (("-sources", origins), ("-cases", recheck)):
        data = {}
        for k in ARMS:
            params = [k, a] if name == "-sources" else [k, a, workers]
            data[k] = fun(*params, reader=read, policies=POLICIES)
            print(k, name, flush=True)
        save(name, data)


if __name__ == "__main__":
    if sys.argv[1] == "main":
        summary(int(sys.argv[2]))
    elif sys.argv[1] == "extra":
        supplemental(int(sys.argv[2]))
    else:
        raise ValueError(sys.argv[1])
