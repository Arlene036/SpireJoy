"""Pair seeds, verify each checkpoint, and summarize the preregistered arms."""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g39_report import cell
from g40_eval import METRICS
from g42_bank import FIRST, N
from g42_config import BASE as PRE_BASE
from g42_config import TEST as PRE_TEST
from g43_design import ARMS, BASE, OUT, POLICIES, STARTS, STEPS, TEST, assisted, parent
from g43_eval import file, lock, read
from v8_collect import digest


def save(tag, data):
    Path(f"results/graph43{tag}.json").write_text(encode(data) + "\n")


def splits():
    from g40_fresh import START as ROOT
    from g40_fresh import STEPS as BATCHES
    from g41_resume import START as REPLAY

    stages = [
        set(TEST),
        set(range(BASE, BASE + STARTS * STEPS)),
        set(PRE_TEST)
        | set(range(PRE_BASE, PRE_BASE + 96 * 4))
        | set(range(FIRST, FIRST + N))
        | set(range(ROOT, ROOT + BATCHES * 8))
        | set(range(REPLAY, REPLAY + 8 * 192)),
    ]
    if len(stages[0]) != 1000 or sum(map(len, stages)) != len(set.union(*stages)):
        raise ValueError("evaluation overlap")


def summarize(lines):
    return {
        "n": len(lines),
        "max_error": max(r["maxerr"] for r in lines),
        **{
            k: sum(r[k] for r in lines)
            for k in (
                "steps",
                "sweeps",
                "options",
                "informative",
                "distinct",
                "winning_options",
            )
        },
        **{
            k: sum((Counter(r.get(k, {})) for r in lines), Counter())
            for k in ("practice", "drills", "late", "rank")
        },
        "natural": {
            h: {k: sum(r["cells"][h][k] for r in lines) for k in lines[0]["cells"][h]}
            for h in HEROES
        },
    }


def training(arm):
    import torch

    from g35_stage_audit import deltas, state
    from g41_resume import make, require
    from g43_train import config

    folder = OUT / arm
    protocol = json.loads((folder / "protocol.json").read_text())
    rows = list(map(json.loads, (folder / "history.jsonl").read_text().splitlines()))
    model = POLICIES[arm + "43"]
    if (
        protocol != config(arm)
        or len(rows) != STEPS
        or json.loads((folder / "complete.json").read_text())
        != {"adam": digest(folder / "base.pt"), "model": identity(model)}
    ):
        raise ValueError("training inputs changed")
    for i, r in enumerate(rows):
        m = r["rank"]
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or r["start"]["edges"] != protocol["start"]["edges"]
            or (
                i % 16 == 0
                and r["start"]
                != (identity(folder / f"step{i}") if i else protocol["start"])
            )
            or m.get("rollouts", 0) != 4 * r["options"]
            or m.get("menus", 0) != r["sweeps"]
            or m.get("candidates", 0) != r["options"]
            or m.get("won", 0) != 4 * r["winning_options"]
            or m.get("pairs", 0) > m.get("possible", 0)
            or (
                r["practice"].get("replays", 0)
                != r["sweeps"] + r["practice"].get("withheld", 0)
            )
            or assisted(arm) != ("drills" in r)
            or (
                assisted(arm)
                and (r["drills"]["attempts"] != 12 or r["late"]["paths"] != 4)
            )
        ):
            raise ValueError(("invalid batch", i))
    net, _ = make()
    snapshot = torch.load(folder / "base.pt", weights_only=True, map_location="cpu")
    net.load_state_dict(snapshot["policy"])
    require(net, model)
    with TemporaryDirectory() as tmp:
        if net.export(Path(tmp)) != identity(model):
            raise ValueError("different exported actor")
    params = {k for k, v in net.named_parameters() if v.requires_grad}
    changed = deltas(state(parent(arm)), state(model), params)
    if not any(r["steps"] for r in rows) and identity(model) != protocol["start"]:
        raise ValueError("actor drift without gradients")
    return {
        "protocol": protocol,
        "parameters": changed,
        "all": summarize(rows),
        "blocks": [summarize(rows[i : i + 32]) for i in range(0, STEPS, 32)],
    }


def receipts(rows):
    marks = Counter()
    cards = {}
    for r in rows:
        marks.update(r["flags"])
        for key, v in r["cards43"].items():
            cards.setdefault(key, Counter()).update(v)
    if (
        not marks["supply_repeat_clear"]
        <= marks["supply_repeat"]
        <= marks["supply_hit"]
        <= marks["supply"]
    ):
        raise ValueError("impossible link")
    return {"events": marks, "cards": cards}


def main():
    from g40_restart import validate
    from g42_report import training as earlier

    splits()
    for a in ("fresh", "victory"):
        validate(a)
    if (
        earlier("joint")
        != json.loads(Path("results/graph42.json").read_text())["train"]["joint"]
    ):
        raise ValueError("practice root mismatch")
    details = {a: training(a) for a in ARMS}
    for a, b in (("strict", "rank"), ("practice", "combine")):
        if (
            details[a]["protocol"]["start"] != details[b]["protocol"]["start"]
            or details[a]["protocol"]["source"] != details[b]["protocol"]["source"]
        ):
            raise ValueError("different treatment inputs")
    games = {k: read(k) for k in POLICIES}
    vocab = load_vocab()
    cells = {
        k: {h: cell(rows, vocab) for h, rows in by.items()} for k, by in games.items()
    }
    marks = {
        k: {h: receipts(rows) for h, rows in by.items()} for k, by in games.items()
    }
    paired = {}
    for a, b in (
        ("rank", "strict"),
        ("combine", "practice"),
        ("strict", "joy"),
        ("rank", "joy"),
        ("practice", "parent"),
        ("combine", "parent"),
        ("victory", "parent"),
        ("combine", "victory"),
        ("rank", "random"),
        ("combine", "random"),
    ):
        paired[a + "-" + b] = {
            h: contrast(games[a + "43"][h], games[b + "43"][h], METRICS) for h in HEROES
        }
    save(
        "",
        {
            "train": details,
            "locks": {k: lock(k) for k in POLICIES},
            "data": {k: digest(file(k)) for k in POLICIES},
            "cells": cells,
            "paired": paired,
            "receipts": marks,
        },
    )


if __name__ == "__main__":
    main()
