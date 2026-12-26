"""Seed-paired summaries of held-out games, with provenance and action checks."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g31_report import summarized
from g34_design import ARMS, OUT, PRE, STEPS, TEST
from g34_eval import METRICS, POLICIES, lock, read
from g34_menus import lock as panel_lock
from v8_collect import digest


def history(k):
    from g34_train import hashes

    return verified_run(k, OUT, PRE, STEPS, POLICIES, hashes())


def verified_run(k, out, parent, steps, policies, source):
    root = out / k
    protocol = json.loads((root / "protocol.json").read_text())
    initial = identity(parent)
    if protocol != {
        "arm": k,
        "start": initial,
        "parent": identity(parent),
        "source": source,
        "steps": steps,
    }:
        raise ValueError("bad initialization")
    logs = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if len(logs) != steps or json.loads(
        (root / "complete.json").read_text()
    ) != identity(policies[k]):
        raise ValueError("unfinished")
    if identity(policies[k])["edges"] != initial["edges"]:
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
        d = r["draft"]
        if (
            d["continuations"] != 3 * r["options"]
            or d["menus"] != r["sweeps"]
            or d["used"] != (d["confirmed"] if k in ("single", "confirm") else 0)
            or (k == "confirm" and d["matched"] != d["used"])
        ):
            raise ValueError("branch or selection mismatch")
        if any(x["cap"] for x in r["cells"].values()):
            raise ValueError("capped training run")
    blocks = []
    for i in range(0, steps, 16):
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
        for tag in ("combat", "extra", "draft"):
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
    x["window"] = dict(sum((Counter(r["window"]) for r in rows), Counter()))
    x["stop"] = Counter(r["stop"] for r in rows)
    x["conversions"] = {
        k: sum(r[k] and r["act1"] for r in rows)
        for k in ("triple", "hard_triple", "has_chain", "repeat_chain")
    }
    return x


def select(cells, equal, arms=ARMS):
    def score(k):
        return tuple(
            sum(cells[k][h][metric] for h in HEROES)
            for metric in ("wins", "act2", "act1")
        )

    w, b, a = score("pre")
    options = [
        k
        for k in arms
        if score(k)[0] > w
        or (score(k)[0] == w and score(k)[1] > b and score(k)[2] >= a)
    ]
    if not options:
        return "win" if equal else "pre"
    return max(options, key=score)


def report():
    vocab = load_vocab()
    training = {k: history(k) for k in ARMS}
    locks = {k: lock(k) for k in POLICIES}
    same = locks["pre"] == locks["win"]
    if same != (sum(x["steps"] for x in training["win"]["blocks"]) == 0):
        raise ValueError("control updates")
    raw = {k: read("pre" if k == "win" and same else k) for k in POLICIES}
    for step in (16, STEPS):
        fixed = json.loads(
            Path(
                "results/graph34-fixed" + ("16" if step == 16 else "") + ".json"
            ).read_text()
        )
        if (
            fixed["step"] != step
            or fixed["inputs"] != panel_lock()
            or any(
                fixed["models"][k]
                != identity(PRE if k == "pre" else OUT / k / f"step{step}")
                for k in POLICIES
            )
        ):
            raise ValueError("wrong panel")
    if any(training[k]["protocol"]["parent"] != locks["pre"]["model"] for k in ARMS):
        raise ValueError("parent mismatch")
    starts = [
        json.loads((OUT / k / "history.jsonl").read_text().splitlines()[0])["cells"]
        for k in ARMS
    ]
    if not all(g == starts[0] for g in starts):
        raise ValueError("unequal initial batch")
    cells = {
        k: {h: seq_cell(rows[h], vocab) for h in HEROES} for k, rows in raw.items()
    }
    comparisons = [
        ("bridge", "win"),
        ("horizon", "bridge"),
        ("confirm", "horizon"),
        ("single", "horizon"),
        ("confirm", "single"),
        ("horizon", "win"),
        ("confirm", "win"),
        ("single", "win"),
    ]
    paired = {
        l + "-" + r: {h: contrast(raw[l][h], raw[r][h], METRICS) for h in HEROES}
        for l, r in comparisons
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
    chosen = select(cells, same)
    print("retain", chosen)
    data = {
        "chosen": chosen,
        "training": training,
        "n": len(TEST),
        "locks": locks,
        "win_equal_pre": same,
        "cells": cells,
        "paired": paired,
        "observations": {
            k: digest(Path(f"results/graph34-{k}.json"))
            for k in ("retry", "fixed", "fixed16")
        },
    }
    Path("results/graph34.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    report()
