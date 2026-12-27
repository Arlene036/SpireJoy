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
from g56_report import training_record as prefix_log
from g57_report import training_record as prior
from g59_eval import file, read
from g59_play import ARMS, adapter, stamp
from g59_policy import ARMS as PLANS
from g59_policy import BASE, END, FIRST, TEST, info, parent
from v8_collect import digest

MATCHES = [
    ("full", "off"),
    ("full", "base"),
    ("single", "base"),
    ("early", "base"),
    ("topFull", "topBase"),
]
CONTRASTS = [
    *MATCHES,
    ("strict", "win"),
    ("course", "win"),
    ("course", "strict"),
    ("sustain", "course"),
    ("sustain", "strict"),
    ("course", "base"),
    ("full", "single"),
    ("full", "early"),
    ("delay", "full"),
    ("topBase", "base"),
    ("topFull", "full"),
    ("topWin", "win"),
    ("greedy", "course"),
    ("topSustain", "sustain"),
    ("greedy", "topWin"),
    ("topSustain", "topWin"),
]


def training_record(arm):
    m = info(arm)
    m.pop("seed")  # The public report never exports seed fields.
    steps = list(map(json.loads, (BASE / arm / "train.jsonl").read_text().splitlines()))
    first = FIRST
    if len(steps) != END - first:
        raise ValueError("truncated history")
    init = m["weights"][str(first)]
    phases = {}
    for i, r in enumerate(steps, first):
        phase = "win" if arm == "victory" else "joint"
        c = Counter(r["counts"])
        if (
            r["step"] != i + 1
            or phase != r["phase"]
            or r["maxerr"] > 5e-4
            or r["source"]["edges"] != init["edges"]
            or (
                i in (FIRST, (FIRST + END) // 2) and r["source"] != m["weights"][str(i)]
            )
            or c["combat_actions"] + c["draft_actions"] != r["options"]
            or c["combat"] + c["draft"] != r["sweeps"]
            or r["winning_options"] != (0 if phase == "pre" else c["branch_wins"])
            or (not (r["informative"] or r["distinct"]) and r["steps"])
        ):
            raise ValueError(("inconsistent PPO update", arm, i))
        phases.setdefault(phase, []).append(r)
    m["phases"] = {}
    for phase, rows in phases.items():
        m["phases"][phase] = {
            **{
                key: sum(x[key] for x in rows)
                for key in (
                    "steps",
                    "options",
                    "sweeps",
                    "informative",
                    "distinct",
                    "winning_options",
                )
            },
            "maxerr": max(r["maxerr"] for r in rows),
            "episodes": len(rows) * 32,
            "counts": sum((Counter(r["counts"]) for r in rows), Counter()),
            "heroes": {
                h: {
                    k: sum(r["cells"][h][k] for r in rows)
                    for k in ("won", "acts", "cap", "branch_cap", "floor", "joy")
                }
                for h in HEROES
            },
        }
    return m


def reach(rs):
    return {
        "decisions": sum(r["steps56"] for r in rs),
        "actions": sum(r["trials56"] for r in rs),
        "first": sum(r["bosses3"] >= 1 for r in rs),
        "last": sum(r["bosses3"] >= 2 for r in rs),
        "caps": sum(r["cap"] for r in rs),
    }


def losses(rs):
    reached = [x for x in rs if x["act1"]]
    drops = [x["exit59"] for x in reached if not x["act2"]]
    return {
        "starts": len(reached),
        "entered": sum(x["exit59"]["entered"] for x in reached),
        "met_boss": sum(x["exit59"]["boss"] for x in reached),
        "stops": Counter(r["stop"] or "unknown" for r in drops),
        "prior_clears": Counter(str(r["cleared"]) for r in drops),
        "early": sum(r["stop"] is not None and r["cleared"] < 3 for r in drops),
        "size": sum(x["size"] for x in reached),
        "first": sum(x["exit59"]["cleared"] >= 1 for x in reached),
        "third": sum(x["exit59"]["cleared"] >= 3 for x in reached),
    }


def verify(audit, checks, training):
    if audit["panel"] != digest(BASE / "hold/complete.json"):
        raise ValueError("unmatched panel")
    for key, m in training.items():
        k = "win" if key == "victory" else key
        if (
            m["tensors"] != audit["weights"][k]
            or checks[k]["model"] != m["tensors"][str(END)]
            or m["prefix"] != prior(parent(key))["tensors"][str(FIRST)]
        ):
            raise ValueError("unmatched training history")
    for k, x in checks.items():
        if x["stamp"] != stamp(k):
            raise ValueError("unverified rollout")
        if ARMS[k].draft:
            m = adapter(ARMS[k].draft)
            if (
                m != audit["adapters"][k]
                or x["adapter"] != m["tensors"]
                or x["model"] != m["prefix"]
            ):
                raise ValueError("unverified draft head")


def main():
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(159100000 <= s < 159701000 for s in TEST)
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
    training = {k: training_record(k) for k in PLANS}
    validated = Path("results/graph59-validate.json")
    audit = Path("results/graph59-audit.json")
    verify(json.loads(audit.read_text()), json.loads(validated.read_text()), training)
    report = {
        "parents": {k: prior(k) for k in ("victory", "strict", "course")},
        "second": {
            k: {h: losses(rs) for h, rs in by.items()} for k, by in data.items()
        },
        "validation": digest(validated),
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
        "audit": digest(audit),
        "training": training,
        "prefix": prefix_log("wide")["phases"]["pre"],
    }
    Path("results/graph59.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
