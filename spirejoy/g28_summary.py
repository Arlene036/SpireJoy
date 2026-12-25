"""Verify complete arms, archive paired test statistics and diagnose graph usage."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity, summarize
from g28_eval import POLICIES, SUBSET, contrast, lock, read
from g28_rollout import OUT, PRE

ARMS = ("win", "strict", "practice")
REPORT = Path("results/graph28.json")
METRICS = (
    "floor",
    "cleared",
    "act1",
    "act2",
    "won",
    "high",
    "joy",
    "old",
    "cap",
    "hit_turn",
    "block_turn",
    "entered",
    "first_clear",
    "first_joy",
)


def check(arm):
    from g28_train import STEPS, hashes

    root = OUT / arm
    meta = json.loads((root / "protocol.json").read_text())
    hist = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if (
        meta
        != {"arm": arm, "source": hashes(), "initial": identity(PRE), "steps": STEPS}
        or len(hist) != STEPS
    ):
        raise ValueError("wrong training protocol")
    phases = []
    for i, d in enumerate(hist):
        if (
            d["practice"] != (arm == "practice" and i < 48)
            or d["step"] != i + 1
            or d["maxerr"] > 0.0005
        ):
            raise ValueError("incorrect schedule or replay")
        if i % 16 == 0 and d["start"] != identity(root / f"step{i}" if i else PRE):
            raise ValueError("inconsistent phase boundary")
    if json.loads((root / "complete.json").read_text()) != identity(POLICIES[arm]):
        raise ValueError("incomplete training")
    for i in range(0, STEPS, 16):
        part = hist[i : i + 16]
        count = {
            k: sum(r[k] for r in part)
            for k in [
                "distinct",
                "sweeps",
                "options",
                "winning_options",
                "informative",
                "steps",
            ]
        }
        results = {
            h: dict(sum((Counter(row["cells"][h]) for row in part), Counter()))
            for h in HEROES
        }
        phases.append(
            dict(
                practice=part[0]["practice"],
                combat=dict(sum((Counter(row["combat"]) for row in part), Counter())),
                maxerr=max(x["maxerr"] for x in part),
                results=results,
                **count,
            )
        )
    if (
        arm == "win"
        and all(not s["steps"] for s in phases)
        and identity(PRE) != identity(POLICIES[arm])
    ):
        raise ValueError("unexplained parameter change")
    return phases


def summarize27(rows, vocab):
    s = summarize(rows, vocab)
    s["means"].update(
        {
            k: mean(r[k] for r in rows)
            for k in (
                "cleared",
                "old",
                "prior_reuse",
                "hit",
                "absorbed",
                "turns",
                "hit_turn",
                "block_turn",
                "entered",
                "first_clear",
                "first_joy",
            )
        }
    )
    for k in ["act1", "act2"]:
        s[k] = sum(x[k] for x in rows)
    s["graph"] = dict(sum((Counter(r["graph"]) for r in rows), Counter()))
    s["with_play"] = dict(
        Counter(k.removesuffix("_CARD") for r in rows for k in set(r["played"]))
    )
    return s


def graph_changes(rows, off):
    on = [r for r in rows if r["opening"] in SUBSET]

    def picks(x):
        return [(a, f, options[j]) for a, f, options, j, _ in x["picks"]]

    return {
        "n": len(on),
        "different": sum(picks(a) != picks(b) for a, b in zip(on, off, strict=True)),
        "delta": contrast(on, off, METRICS),
    }


def report():
    history = {k: check(k) for k in ARMS}
    keys = [*ARMS, "mid"]
    if identity(PRE) != identity(POLICIES["win"]):
        keys.append("pre")
    rows = {k: read(k) for k in keys}
    vocab = load_vocab()
    arms = {
        k: {h: summarize27(r, vocab) for h, r in groups.items()}
        for k, groups in rows.items()
    }
    pairs = {
        a + "-" + b: {h: contrast(rows[a][h], rows[b][h], METRICS) for h in HEROES}
        for a, b in (
            ("practice", "strict"),
            ("practice", "win"),
            ("practice", "mid"),
            ("mid", "win"),
            ("strict", "win"),
        )
    }
    subset = {}
    for k in ("strict", "practice", "mid", "win"):
        off = read(k + "-off")
        subset[k] = {h: graph_changes(rows[k][h], off[h]) for h in HEROES}
    locks = {k: lock(k) for k in [*keys, *[k + "-off" for k in subset]]}
    result = {
        "history": history,
        "cells": arms,
        "paired": pairs,
        "graph": subset,
        "win_equal_pre": identity(PRE) == identity(POLICIES["win"]),
        "locks": locks,
    }
    REPORT.write_text(encode(result) + "\n")
    for k in keys:
        for h in HEROES:
            s = arms[k][h]
            print(
                k,
                h,
                s["wins"],
                s["act1"],
                s["means"]["floor"],
                round(s["means"]["joy"], 4),
                s["capped"],
            )


if __name__ == "__main__":
    report()
