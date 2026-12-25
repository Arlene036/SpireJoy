"""Verify recorded training histories and compute paired summaries."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g30_summary import cell
from g31_eval import CROSS, METRICS, POLICIES, SUBSET, lock, prepare, read
from g31_rollout import ARMS, OUT, PRE, STEPS
from g31_stages import register
from v8_collect import digest


def history(k):
    from g31_fresh import sources
    from g31_train import hashes

    root = OUT / k
    plan = json.loads((root / "protocol.json").read_text())
    logs = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    initial = identity(PRE)
    if k == "blind":
        initial["edges"] = digest(PRE / "off.json")
    if k == "fresh":
        initial = identity(root / "step0")
        expected = {"initial": initial, "source": sources()}
        if any(x["pre"] != (i < STEPS // 2) for i, x in enumerate(logs)):
            raise ValueError("phase mismatch")
    else:
        expected = {
            "arm": k,
            "parent": identity(PRE),
            "start": initial,
            "source": hashes(),
            "steps": STEPS,
        }
    if plan != expected or len(logs) != STEPS:
        raise ValueError("different training protocol")
    final = identity(POLICIES[k])
    if final != json.loads((root / "complete.json").read_text()):
        raise ValueError("endpoint mismatch")
    for i, x in enumerate(logs):
        if (
            x["step"] != i + 1
            or x["maxerr"] > 5e-4
            or x["start"]["edges"] != initial["edges"]
        ):
            raise ValueError("policy mismatch")
        if i % 16 == 0 and x["start"] != (
            identity(root / f"step{i}") if i else initial
        ):
            raise ValueError("checkpoint mismatch")
    if final["edges"] != initial["edges"]:
        raise ValueError("unexpected graph change")
    blocks = []
    for i in (0, STEPS // 2):
        rows = logs[i : i + STEPS // 2]
        block = {
            key: sum(x.get(key, 0) for x in rows)
            for key in (
                "sweeps",
                "options",
                "distinct",
                "winning_options",
                "informative",
                "steps",
                "seconds",
                "margin",
                "changed",
                "branch_wins",
            )
        }
        block.update(
            {
                key: dict(sum((Counter(x.get(key, {})) for x in rows), Counter()))
                for key in ("extra", "combat")
            }
        )
        block["maxerr"] = max(x["maxerr"] for x in rows)
        block["outcomes"] = {
            h: {k: sum(x["cells"][h][k] for x in rows) for k in rows[0]["cells"][h]}
            for h in HEROES
        }
        blocks.append(block)
    return {"protocol": plan, "halves": blocks}


def summarized(rows, vocab):
    x = cell(rows, vocab)
    x["audit"] = sum((Counter(r["audit"]) for r in rows), Counter())
    x["reviewed_usage"] = sum(
        (Counter(tags) for r in rows for tags in r["usage"].values()), Counter()
    )
    return x


def cross(a, b):
    def picks(r):
        return [(act, floor, o[i]) for act, floor, o, i, _ in r["picks"]]

    left, right = ([r for r in rows if r["opening"] in SUBSET] for rows in (a, b))
    return {
        "n": len(left),
        "different": sum(
            picks(x) != picks(y) for x, y in zip(left, right, strict=True)
        ),
        "delta": contrast(left, right, METRICS),
    }


def report():
    register()
    vocab = load_vocab()
    for k in CROSS:
        prepare(k)
    training = {k: history(k) for k in (*ARMS, "fresh")}
    null = json.loads(Path("results/graph31-null.json").read_text())
    if (
        null["initial"] != identity(POLICIES["random"])
        or null["steps"]
        or null["runs"] != 32 * STEPS
        or null["source"] != training["fresh"]["protocol"]["source"]
    ):
        raise ValueError("unmatched random control")
    same = identity(PRE) == identity(POLICIES["win"])
    if same and any(b["steps"] for b in training["win"]["halves"]):
        raise ValueError("unexpected identical weights")
    locks = {k: lock(k) for k in POLICIES}
    raw = {k: read(k) for k in POLICIES if k != "win" or not same}
    if same:
        if locks["win"] != locks["pre"]:
            raise ValueError("different readout")
        raw["win"] = raw["pre"]
    fixed = json.loads(Path("results/graph31-fixed.json").read_text())
    if any(fixed["locks"][k] != locks[k] for k in ("pre", *ARMS)):
        raise ValueError("unmatched sample")
    out = {
        "training": training,
        "random_control": null,
        "locks": locks,
        "win_equal_pre": same,
        "cells": {
            k: {h: summarized(rows[h], vocab) for h in HEROES}
            for k, rows in raw.items()
        },
    }
    test = [
        ("fresh", "half"),
        ("fresh", "random"),
        ("joint", "win"),
        ("steady", "joint"),
        ("repeat", "steady"),
        ("repeat", "blind"),
        ("steady", "win"),
        ("repeat", "win"),
    ]
    out["paired"] = {
        a + "-" + b: {h: contrast(raw[a][h], raw[b][h], METRICS) for h in HEROES}
        for a, b in test
    }
    pairs = [
        ("repeat", "repeat-off"),
        ("blind-on", "blind"),
        ("repeat", "blind-on"),
        ("repeat-off", "blind"),
    ]
    out["cross"] = {
        a + " vs " + b: {h: cross(raw[a][h], raw[b][h]) for h in HEROES}
        for a, b in pairs
    }
    Path("results/graph31.json").write_text(encode(out) + "\n")
    for k in raw:
        print(
            k,
            [
                (
                    h,
                    x["wins"],
                    x["act1"],
                    x["act2"],
                    round(x["means"]["floor"], 3),
                    x["capped"],
                )
                for h, x in out["cells"][k].items()
            ],
        )


if __name__ == "__main__":
    report()
