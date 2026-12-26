"""Summarize paired A10 games and check all policy and provenance boundaries."""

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
from g50_bank import TEST as PRIOR
from g50_followup import EXTRA as REPEAT
from g51_bank import ROOT, SPLIT, TEST, path, tasks
from g51_clean import ARMS, BASE, lock, read
from g51_eval import file
from v8_collect import digest

GRAPH_CHECK = [
    ("free51", "blind51"),
    ("heavy51", "blind51"),
    ("heavy51", "free51"),
    ("free51", "combat51"),
]
EXTRA = [
    ("pre51", "victory51"),
    ("two51", "victory51"),
    ("two51", "pre51"),
    ("strict51", "win51"),
    ("free51", "limited51"),
    ("cold51", "free51"),
    ("free51", "primary51"),
    ("plan51", "mainplan51"),
    ("freeplan51", "plan51"),
]


def ppo():
    stages = {}
    prev = None
    for arm in ["fresh", "victory"]:
        root = BASE / arm
        log = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
        origin = json.loads((root / "protocol.json").read_text())
        if (
            len(log) != 128
            or log[0]["start"] != origin["initial"]
            or (prev and origin["initial"] != prev)
            or [x["step"] for x in log] != list(range(1, 129))
        ):
            raise ValueError("different budgets or initializations")
        prev = origin["initial"]
        for name, part in (
            [("win", log)]
            if arm == "victory"
            else [("pre", log[:64]), ("joint", log[64:])]
        ):
            if not all(x["phase"] == name for x in part):
                raise ValueError("incorrect phase")
            stages[name] = dict(
                episodes=len(part) * 32,
                max_error=max(x["maxerr"] for x in part),
                **{
                    k: sum(x[k] for x in part)
                    for k in (
                        "informative",
                        "sweeps",
                        "options",
                        "distinct",
                        "branch_wins",
                        "changed",
                        "steps",
                    )
                },
                heroes={
                    h: {
                        m: sum(x["cells"][h][m] for x in part)
                        for m in part[0]["cells"][h]
                    }
                    for h in HEROES
                },
            )
    return stages


def screen(tag):
    stats = {h: Counter() for h in HEROES}
    for t in tasks(tag):
        rec = json.loads(path(t).read_text())
        for x in rec["probes"]:
            if any(abs(v) > 500000 for q in x[5] for v in q):
                raise ValueError("unbounded trial")
        stats[t[1]].update(rec["counts"])
    if stats != json.loads((ROOT / tag / "totals.json").read_text()):
        raise ValueError("inconsistent simulation")
    return stats


def validate():
    parts = [
        set(TEST),
        set(PRIOR),
        set(REPEAT),
        set(range(143100000, 143101024)),
        set(range(142000000, 142000096)),
    ] + [set(range(s, s + n)) for s, n in SPLIT.values()]
    if len(set(TEST)) != 1000 or sum(map(len, parts)) != len(set.union(*parts)):
        raise ValueError("overlap")
    arms = {
        k: json.loads((ROOT / k / "training.json").read_text())
        for k in ["free", "limited"]
    }
    for field in ["source", "steps", "sizes", "groups"]:
        if arms["free"][field] != arms["limited"][field]:
            raise ValueError("incompatible runs")
    return arms


def main():
    train = validate()
    games = {k: read(k) for k in ARMS}
    locks = {k: lock(k) for k in ARMS}
    vocab = load_vocab()
    cells = {
        k: {h: cell(rows, vocab) for h, rows in by.items()} for k, by in games.items()
    }
    marks = {
        k: {
            h: {
                **receipts(rows),
                "resource": sum((Counter(r["resource48"]) for r in rows), Counter()),
                "discard_windows": sum(
                    (Counter(r["choices44"]) for r in rows), Counter()
                ),
            }
            for h, rows in by.items()
        }
        for k, by in games.items()
    }
    pairs = sorted(
        {
            *GRAPH_CHECK,
            *EXTRA,
            *[(k, "ref51") for k in games if k != "ref51"],
        }
    )
    paired = {
        a + "-" + b: {h: contrast(games[a][h], games[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    report = {
        "train": train,
        "screen": {tag: screen(tag) for tag in SPLIT},
        "ppo": ppo(),
        "evidence": {
            k: digest(Path(f"results/graph51-{k}.json"))
            for k in ("graph", "audit", "skip")
        },
        "max_floor": {
            k: {h: max(r["floor"] for r in rs) for h, rs in by.items()}
            for k, by in games.items()
        },
        "locks": locks,
        "data": {k: digest(file(k)) for k in games},
        "cells": cells,
        "stages": {
            k: {h: stages(rows) for h, rows in group.items()}
            for k, group in games.items()
        },
        "paired": paired,
        "draft_flips": {
            a + "-" + b: {h: graph_effect(games[a][h], games[b][h]) for h in HEROES}
            for a, b in GRAPH_CHECK
        },
        "receipts": marks,
    }
    Path("results/graph51.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
