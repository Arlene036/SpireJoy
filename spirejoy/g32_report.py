"""Seed-paired summaries of held-out games, with provenance and action checks."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g31_report import summarized
from g32_eval import CROSS, METRICS, POLICIES, SUBSET, TEST, lock, prepare, read
from g32_probe import OUT, PRE
from g32_rollout import ARMS, STEPS
from v8_collect import digest


def history(k):
    from g32_train import hashes

    root = OUT / k
    protocol = json.loads((root / "protocol.json").read_text())
    initial = identity(PRE)
    if k == "strong":
        if json.loads((root / "step16" / "edges.json").read_text())["coefficients"] != [
            2 * v for v in json.loads((PRE / "edges.json").read_text())["coefficients"]
        ]:
            raise ValueError("bad boost")
        initial["edges"] = digest(root / "step16" / "edges.json")
    if protocol != {
        "arm": k,
        "start": initial,
        "parent": identity(PRE),
        "source": hashes(),
        "steps": STEPS,
    }:
        raise ValueError("bad initialization")
    logs = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if len(logs) != STEPS or json.loads(
        (root / "complete.json").read_text()
    ) != identity(POLICIES[k]):
        raise ValueError("unfinished")
    if identity(POLICIES[k])["edges"] != initial["edges"]:
        raise ValueError("changed graph")
    for i, r in enumerate(logs):
        if (
            i + 1 != r["step"]
            or r["maxerr"] > 5e-4
            or r["start"]["edges"] != initial["edges"]
        ):
            raise ValueError("replay error")
        if i % 16 == 0 and r["start"] != (
            identity(root / f"step{i}") if i else initial
        ):
            raise ValueError("wrong start")
    blocks = []
    for i in range(0, STEPS, 16):
        rows = logs[i : i + 16]
        stats = {
            key: sum(x[key] for x in rows)
            for key in (
                "steps",
                "informative",
                "distinct",
                "options",
                "sweeps",
                "seconds",
                "winning_options",
            )
        }
        for tag in ("combat", "extra"):
            stats[tag] = dict(sum((Counter(x[tag]) for x in rows), Counter()))
        stats["outcomes"] = {
            h: {
                key: sum(x["cells"][h][key] for x in rows)
                for key in rows[0]["cells"][h]
            }
            for h in HEROES
        }
        stats["maxerr"] = max(x["maxerr"] for x in rows)
        blocks.append(stats)
    return {"protocol": protocol, "blocks": blocks}


def seq_cell(rows, vocab):
    x = summarized(rows, vocab)
    x["seq"] = dict(sum((Counter(r["seq"]) for r in rows), Counter()))
    x["means"].update({k: sum(r[k] for r in rows) / len(rows) for k in METRICS})
    x["win_sizes"] = [r["size"] for r in rows if r["won"]]
    return x


def cross(a, b):
    def picks(x):
        return [(t, f, o[i]) for t, f, o, i, _ in x["picks"]]

    first, second = ([r for r in rows if r["opening"] in SUBSET] for rows in (a, b))
    if [r["opening"] for r in first] != SUBSET:
        raise ValueError("wrong subset")
    return {
        "n": len(first),
        "different": sum(
            picks(x) != picks(y) for x, y in zip(first, second, strict=True)
        ),
        "delta": contrast(first, second, METRICS),
    }


def report():
    vocab = load_vocab()
    training = {k: history(k) for k in ARMS}
    for k in CROSS:
        prepare(k)
    locks = {k: lock(k) for k in POLICIES}
    same = locks["pre"] == locks["win"]
    if same and any(g["steps"] for g in training["win"]["blocks"]):
        raise ValueError("identical actor after updates")
    raw = {k: read("pre" if k == "win" and same else k) for k in POLICIES}
    fixed = json.loads(Path("results/graph32-fixed.json").read_text())
    if any(fixed["locks"][k] != locks[k] for k in ("pre", *ARMS)):
        raise ValueError("unmatched checkpoint")
    for f in ("probe", "counter"):
        if json.loads(Path("results/graph32-" + f + ".json").read_text())[
            "model"
        ] != identity(PRE):
            raise ValueError("unmatched source")
    cells = {
        k: {h: seq_cell(rows[h], vocab) for h in HEROES} for k, rows in raw.items()
    }
    pairs = [
        ("joint", "win"),
        ("replay", "joint"),
        ("bridge", "replay"),
        ("strong", "bridge"),
        ("replay", "win"),
        ("bridge", "win"),
        ("strong", "win"),
    ]
    paired = {
        a + "-" + b: {h: contrast(raw[a][h], raw[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    crossed = [
        ("bridge", "bridge-off"),
        ("strong", "strong-off"),
        ("bridge-high", "bridge"),
        ("strong", "strong-base"),
        ("strong-base", "bridge"),
        ("strong", "bridge-high"),
        ("strong-off", "bridge-off"),
    ]
    tests = {
        a + " vs " + b: {h: cross(raw[a][h], raw[b][h]) for h in HEROES}
        for a, b in crossed
    }
    for k in ARMS:
        print(
            k,
            [
                (
                    h,
                    x["wins"],
                    x["act1"],
                    x["act2"],
                    x["means"]["floor"],
                    round(x["means"]["extended"], 4),
                    x["capped"],
                )
                for h, x in cells[k].items()
            ],
            flush=True,
        )
    out = {
        "training": training,
        "win_equal_pre": same,
        "n": len(TEST),
        "locks": locks,
        "cells": cells,
        "paired": paired,
        "cross": tests,
    }
    Path("results/graph32.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report()
