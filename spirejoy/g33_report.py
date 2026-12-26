"""Seed-paired summaries of held-out games, with provenance and action checks."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g31_report import summarized
from g33_confirm import CONFIRM
from g33_design import ARMS, OUT, PRE, STEPS, SUBSET, TEST
from g33_eval import CROSS, METRICS, POLICIES, lock, prepare, read
from g33_noise import screen
from g33_probe import lock as panel_lock
from v8_collect import digest


def history(k):
    from g33_train import hashes

    root = OUT / k
    protocol = json.loads((root / "protocol.json").read_text())
    initial = identity(PRE)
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
        stats["maxkl"] = max(x["kl"] for x in rows)
        stats["aux_average"] = sum(x.get("aux_cost", 0.0) for x in rows) / len(rows)
        stats["maxerr"] = max(x["maxerr"] for x in rows)
        blocks.append(stats)
    return {"protocol": protocol, "blocks": blocks}


def seq_cell(rows, vocab):
    x = summarized(rows, vocab)
    x["seq"] = dict(sum((Counter(r["seq"]) for r in rows), Counter()))
    x["means"].update({k: sum(r[k] for r in rows) / len(rows) for k in METRICS})
    x["win_sizes"] = [r["size"] for r in rows if r["won"]]
    x["stop"] = Counter(r["stop"] for r in rows)
    x["conversions"] = {
        k: sum(r[k] and r["act1"] for r in rows)
        for k in ("triple", "hard_triple", "has_chain", "repeat_chain")
    }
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
    fixed = json.loads(Path("results/graph33-fixed.json").read_text())
    if (
        fixed["step"] != STEPS
        or fixed["evidence"] != panel_lock()
        or any(fixed["models"][k] != locks[k]["model"] for k in ("pre", *ARMS))
    ):
        raise ValueError("unmatched fixed panel")
    check = json.loads((OUT / "confirmation.json").read_text())
    if any(check[k] != v for k, v in panel_lock().items()):
        raise ValueError("different continuation data")
    confirmation = {"collector": check["script"], "continuation": panel_lock()}
    for h in HEROES:
        starts = [v["opening"] for v in check[h]]
        if (
            starts != sorted(set(starts))
            or not set(starts) <= set(CONFIRM)
            or any(v["hero"] != h for v in check[h])
        ):
            raise ValueError("unmatched confirmation")
        confirmation[h] = {
            "menus": len(starts),
            "options": sum(r["n"] for r in check[h]),
            "single": screen(check[h], 1),
            "agreement": screen(check[h], 3),
        }
    Path("results/graph33-confirm.json").write_text(encode(confirmation) + "\n")
    if any(training[k]["protocol"]["parent"] != locks["pre"]["model"] for k in ARMS):
        raise ValueError("parent changed")
    if not same and not sum(r["steps"] for r in training["win"]["blocks"]):
        raise ValueError("control changed with no update")
    first = [
        json.loads((OUT / k / "history.jsonl").read_text().splitlines()[0])["cells"]
        for k in ARMS
    ]
    if not all(v == first[0] for v in first):
        raise ValueError("different initial samples")
    cells = {
        k: {h: seq_cell(rows[h], vocab) for h in HEROES} for k, rows in raw.items()
    }
    pairs = [
        ("ppo", "win"),
        ("smooth", "ppo"),
        ("rank", "smooth"),
        ("rank", "ppo"),
        ("dual", "rank"),
        ("dual", "ppo"),
        ("dual", "win"),
        ("rank", "win"),
    ]
    paired = {
        a + "-" + b: {h: contrast(raw[a][h], raw[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    crossed = [(a, b) for a, b in CROSS.values()]
    for k, (a, b) in CROSS.items():
        crossed.extend([(k, b), (a, k)])
    chosen = max(
        ARMS,
        key=lambda k: tuple(
            sum(cells[k][h][m] for h in HEROES) for m in ("wins", "act2", "act1")
        ),
    )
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
        "chosen": chosen,
        "observations": {
            f: digest(Path("results") / f"graph33-{f}.json")
            for f in ("fixed", "noise", "confirm")
        },
        "win_equal_pre": same,
        "n": len(TEST),
        "locks": locks,
        "cells": cells,
        "paired": paired,
        "cross": tests,
    }
    Path("results/graph33.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    report()
