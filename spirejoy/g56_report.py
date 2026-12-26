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
from g56_cross import verify
from g56_eval import file, read
from g56_panel import PANEL
from g56_pilot import BASE, TEST
from g56_play import ARMS, info, stamp
from g56_policy import ARMS as PLANS
from g56_policy import MID, STEPS
from v8_collect import digest

MATCHES = [("full", "off")]
CONTRASTS = [
    *MATCHES,
    ("full", "win"),
    ("full", "blind"),
    ("off", "blind"),
    ("full", "pre"),
    ("pre", "win"),
    ("full", "raw"),
    ("raw", "cold"),
    ("full", "wide"),
    ("wide", "win"),
    ("full", "toDeep"),
    ("toWide", "wide"),
    ("toDeep", "wide"),
    ("full", "toWide"),
    ("full", "noCancel"),
    ("wide", "bareWide"),
    ("guard", "base"),
    ("dual", "base"),
    ("both", "guard"),
    ("both", "dual"),
    ("both", "base"),
]


def training_record(arm):
    m = info(arm)
    m.pop("seed")  # The public report never exports seed fields.
    steps = list(map(json.loads, (BASE / arm / "train.jsonl").read_text().splitlines()))
    if len(steps) != STEPS:
        raise ValueError("truncated history")
    init = m["weights"]["0"]
    phases = {}
    for i, r in enumerate(steps):
        phase = "win" if arm == "victory" else "pre" if i < MID else "joint"
        c = Counter(r["counts"])
        if (
            r["step"] != i + 1
            or phase != r["phase"]
            or r["maxerr"] > 5e-4
            or r["source"]["edges"] != init["edges"]
            or (i in (0, MID) and r["source"] != m["weights"][str(i)])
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


def main():
    graph = verify()
    credit = json.loads(Path("results/graph56-credit.json").read_text())
    if any(stamp(k) != v for k, v in credit["sources"].items()):
        raise ValueError("credit test from different actors")
    if (
        len(TEST) != 1000
        or len(set(TEST)) != 1000
        or not all(153100000 <= s < 153701000 for s in TEST)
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
    audit = json.loads(Path("results/graph56-audit.json").read_text())
    if audit["panel"] != digest(PANEL / "complete.json") or any(
        audit["weights"][k] != v["tensors"] for k, v in training.items()
    ):
        raise ValueError("unmatched training or predictions")
    validated = Path("results/graph56-validate.json")
    checks = json.loads(validated.read_text())
    for k, m in training.items():
        if m["tensors"] != {i: x["model"] for i, x in checks[k].items()}:
            raise ValueError("replay drift")
    report = {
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
        "audit": digest(Path("results/graph56-audit.json")),
        "training": training,
        "ablation": graph,
        "credit": digest(Path("results/graph56-credit.json")),
        "pilot": digest(Path("results/graph56-pilot.json")),
    }
    Path("results/graph56.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
