"""Verify complete arms, archive paired test statistics and diagnose graph usage."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g28_summary import summarize27
from g29_eval import OUT, POLICIES, PRE, SUBSET, lock, read
from joyrm.curriculum29 import ARMS, phase

REPORT = Path("results/graph29.json")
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
    "productive",
    "elite_reach",
    "elite_clear",
    "boss_reach",
    "links3",
    "draws3",
    "combat_length",
    "removals",
)


def check(arm):
    from g29_train import STEPS, hashes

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
        if d["phase"] != phase(arm, i) or d["step"] != i + 1 or d["maxerr"] > 0.0005:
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
                phase=part[0]["phase"],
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


def summarize29(rows, vocab):
    entry = summarize27(rows, vocab)
    entry["means"].update(
        {k: mean(r[k] for r in rows) for k in METRICS if k not in entry["means"]}
    )
    entry["encounters"] = dict(sum((Counter(r["encounters"]) for r in rows), Counter()))
    entry["conflict_runs"] = sum(r["conflict"] is not None for r in rows)
    return entry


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
        k: {h: summarize29(r, vocab) for h, r in groups.items()}
        for k, groups in rows.items()
    }
    pairs = {
        a + "-" + b: {h: contrast(rows[a][h], rows[b][h], METRICS) for h in HEROES}
        for a, b in (
            ("delayed", "flat"),
            ("delayed", "immediate"),
            ("delayed", "mid"),
            ("delayed", "win"),
            ("flat", "win"),
            ("immediate", "win"),
        )
    }
    subset = {}
    for k in (*ARMS, "mid"):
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
