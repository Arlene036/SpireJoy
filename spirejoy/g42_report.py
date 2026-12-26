"""Rebuild the provenance chain and summarize fresh paired rollouts."""

import json
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g39_report import cell
from g40_eval import METRICS
from g42_bank import FIRST, OUT, PRE, RESERVE, N, bank, source
from g42_config import ARMS, BASE, STARTS, STEPS, TEST, TRIALS, practice
from g42_eval import POLICIES, lock, read
from g42_export import check, raw
from v8_collect import digest


def save(suffix, result):
    Path(f"results/graph42{suffix}.json").write_text(encode(result) + "\n")


def population():
    fit, test = bank(), bank(test=True)
    d = json.loads((OUT / "bank.json").read_text())
    panel = {}
    for h in HEROES:
        panel[h] = {}
        for key in ("boss", "late"):
            a, b = fit[h][key], test[h][key]
            if not a or not b or set(a) & set(b):
                raise ValueError("invalid holdout")
            panel[h][key] = {
                "available": len(a),
                "used": min(STEPS, len(a)),
                "test": len(b),
            }
        panel[h]["cap"] = sum(bool(r[2]) for r in d["rows"] if r[0] == h)
        panel[h]["won"] = sum(r[5] for r in d["rows"] if r[0] == h)
    return {"per_hero": N, "reserved": RESERVE, "counts": panel}


def training(arm):
    from g35_stage_audit import deltas, state
    from g42_train import hashes, load

    root = OUT / arm
    start = source()["model"]
    protocol = {"arm": arm, "steps": STEPS, "start": start, "source": hashes(arm)}
    if json.loads((root / "protocol.json").read_text()) != protocol:
        raise ValueError("changed protocol")
    rows = list(map(json.loads, (root / "history.jsonl").read_text().splitlines()))
    if len(rows) != STEPS or json.loads((root / "complete.json").read_text()) != {
        "adam": digest(root / "base.pt"),
        "model": identity(raw(arm)),
    }:
        raise ValueError("incomplete run")
    for i, r in enumerate(rows):
        if (
            r["step"] != i + 1
            or r["maxerr"] > 5e-4
            or r["start"]["edges"] != start["edges"]
            or (
                i % 16 == 0
                and r["start"] != identity(PRE if not i else root / f"step{i}")
            )
            or ("practice" in r) != (arm != "win")
            or ("drills" in r) != practice(arm)
            or ("late" in r) != practice(arm)
            or (
                practice(arm)
                and (
                    r["drills"]["attempts"] != TRIALS * len(HEROES)
                    or r["late"]["paths"] != 2 * len(HEROES)
                )
            )
        ):
            raise ValueError("invalid update")
    net, _ = load(arm)
    params = {k for k, p in net.named_parameters() if p.requires_grad}
    changes = deltas(state(PRE), state(raw(arm)), params)

    def totals(part):
        return {
            "last": part[-1]["step"],
            "maxerr": max(r["maxerr"] for r in part),
            "outcomes": {
                h: {k: sum(r["cells"][h][k] for r in part) for k in part[0]["cells"][h]}
                for h in HEROES
            },
            **{
                k: sum(r[k] for r in part)
                for k in (
                    "steps",
                    "distinct",
                    "options",
                    "sweeps",
                    "informative",
                    "winning_options",
                )
            },
            **{
                k: sum((Counter(r.get(k, {})) for r in part), Counter())
                for k in ("combat", "practice", "late", "drills")
            },
        }

    return {
        "protocol": protocol,
        "parameters": changes,
        "totals": totals(rows),
        "groups": [totals(rows[i : i + 32]) for i in range(0, len(rows), 32)],
    }


def verify_starts():
    from g40_fresh import START as F0
    from g40_fresh import STEPS as F_COUNT
    from g41_report import training as history
    from g41_resume import START as T0

    old = json.loads(Path("results/graph41.json").read_text())
    for name in ("shared", "hold"):
        if history(name) != old["train"][name]:
            raise ValueError("earlier runs drifted")
    if PRE.name != "step128" or identity(PRE) != old["locks"]["hold41"]["model"]:
        raise ValueError("incorrect policy")
    parts = [
        set(TEST),
        set(range(BASE, BASE + STARTS * STEPS)),
        set(range(FIRST, FIRST + N)),
        set(range(F0, F0 + 8 * F_COUNT)) | set(range(T0, T0 + 8 * 192)),
    ]
    if len(parts[0]) != 1000 or sum(map(len, parts)) != len(set().union(*parts)):
        raise ValueError("overlap")


def summary():
    verify_starts()
    train = {arm: training(arm) for arm in ARMS}
    locks = {k: lock(k) for k in POLICIES}
    if check() != locks["combat42"]["model"]:
        raise ValueError("combat control drifted")
    games = {k: read(k) for k in POLICIES}
    vocab = load_vocab()
    cells = {k: {h: cell(v[h], vocab) for h in HEROES} for k, v in games.items()}
    pairs = {}
    for a, b in (
        ("joy", "random"),
        ("strict", "random"),
        ("strict", "joy"),
        ("parent", "strict"),
        ("win", "parent"),
        ("base", "win"),
        ("base", "parent"),
        ("joint", "base"),
        ("joint", "combat"),
        ("combat", "parent"),
        ("joint", "parent"),
        ("joint", "strict"),
    ):
        pairs[a + "-" + b] = {
            h: contrast(games[a + "42"][h], games[b + "42"][h], METRICS) for h in HEROES
        }
    save(
        "",
        {
            "train": train,
            "population": population(),
            "locks": locks,
            "cells": cells,
            "paired": pairs,
        },
    )


if __name__ == "__main__":
    summary()
