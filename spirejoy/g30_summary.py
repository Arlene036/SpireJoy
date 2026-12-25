"""Verify training lineage and publish seed-paired aggregate results."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity, summarize
from g28_eval import contrast
from g30_eval import METRICS, POLICIES, SUBSET, lock, read
from g30_rollout import ARMS, OUT, PRE, STEPS, phase

REPORT = Path("results/graph30.json")


def history(key):
    from g30_train import hashes

    root = OUT / key
    plan = json.loads((root / "protocol.json").read_text())
    if plan != {
        "source": hashes(),
        "arm": key,
        "steps": STEPS,
        "initial": identity(PRE),
    }:
        raise ValueError("different starting conditions")
    rows = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if len(rows) != STEPS or json.loads(
        (root / "complete.json").read_text()
    ) != identity(POLICIES[key]):
        raise ValueError("missing endpoint")
    result = []
    for i, r in enumerate(rows):
        if r["phase"] != phase(key, i) or r["step"] != i + 1 or r["maxerr"] > 5e-4:
            raise ValueError("invalid training data")
        if i % 16 == 0 and r["start"] != identity(root / f"step{i}" if i else PRE):
            raise ValueError("checkpoint mismatch")
    for offset in range(0, STEPS, 16):
        group = rows[offset : offset + 16]
        body = {
            k: sum(x[k] for x in group)
            for k in (
                "distinct",
                "sweeps",
                "options",
                "steps",
                "winning_options",
                "informative",
                "seconds",
            )
        }
        body.update(
            combat=dict(sum((Counter(x["combat"]) for x in group), Counter())),
            maxerr=max(x["maxerr"] for x in group),
            phase=group[0]["phase"],
        )
        body["results"] = {
            h: dict(sum((Counter(row["cells"][h]) for row in group), Counter()))
            for h in HEROES
        }
        result.append(body)
    return result


def cell(rows, vocab):
    entry = summarize(rows, vocab)
    entry["means"].update({k: mean(g[k] for g in rows) for k in METRICS})
    for k in ("encounters", "review", "evidence"):
        entry[k] = dict(sum((Counter(g[k]) for g in rows), Counter()))
    for k in ("act1", "act2", "first_elite", "first_boss", "boss_reach", "elite_reach"):
        entry[k] = sum(g[k] for g in rows)
    usage = defaultdict(Counter)
    for g in rows:
        for c, tags in g["usage"].items():
            usage[c].update(tags)
    entry["usage"] = usage
    return entry


def compare(on, off):
    def picks(r):
        return [(a, f, o[i]) for a, f, o, i, _ in r["picks"]]

    ref = [r for r in on if r["opening"] in SUBSET]
    return {
        "different": sum(picks(x) != picks(y) for x, y in zip(ref, off, strict=True)),
        "n": len(ref),
        "delta": contrast(ref, off, METRICS),
    }


def report():
    traces = {k: history(k) for k in ARMS}
    same = identity(PRE) == identity(POLICIES["win"])
    if not same and not sum(row["steps"] for row in traces["win"]):
        raise ValueError("unexpected update")
    vocab = load_vocab()
    keys = list(ARMS) if same else [*ARMS, "pre"]
    rows = {k: read(k) for k in keys}
    off = {k: read(k + "-off") for k in ARMS}
    cells = {k: {h: cell(v[h], vocab) for h in HEROES} for k, v in rows.items()}
    pairs = {
        a + "-" + b: {h: contrast(rows[a][h], rows[b][h], METRICS) for h in HEROES}
        for a, b in [
            ("hard", "uniform"),
            ("settled", "hard"),
            ("settled", "uniform"),
            ("uniform", "win"),
            ("hard", "win"),
            ("settled", "win"),
        ]
    }
    result = {
        "cells": cells,
        "paired": pairs,
        "history": traces,
        "win_equal_pre": same,
        "locks": {k: lock(k) for k in [*keys, *[k + "-off" for k in ARMS]]},
        "graph": {k: {h: compare(rows[k][h], off[k][h]) for h in HEROES} for k in ARMS},
    }
    REPORT.write_text(encode(result) + "\n")
    for k in keys:
        for h, d in cells[k].items():
            print(
                k,
                h,
                d["wins"],
                d["act1"],
                d["act2"],
                d["means"]["floor"],
                d["means"]["joy"],
            )


if __name__ == "__main__":
    report()
