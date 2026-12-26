"""Summarize paired A10 games and check all policy and provenance boundaries."""

import json
import math
import struct
from collections import Counter
from pathlib import Path

from effect_rules import load_vocab
from g26_eval import HEROES, encode, identity
from g28_eval import contrast
from g39_report import cell
from g43_design import TEST as OLD_TEST
from g43_report import receipts
from g44_controls import controls
from g44_data import OUT, PRE, SPLITS, TEST, folder
from g44_eval import file, lock, read
from g44_play import POLICIES
from g44_scale import extend
from v8_collect import digest

METRICS = (
    "floor",
    "complete_j",
    "won",
    "act1",
    "act2",
    "cleared",
    "skip_fraction",
    "discard_payoff",
    "burn_hit_redrawn",
    "triple",
    "guarded",
)


def active_weights(folder, route):
    # E2EW stores both heads. An unused head can change the file digest.
    data = (folder / (route + ".e2ew")).read_bytes()
    magic, version, n = struct.unpack("<4sII", data[:12])
    if magic != b"E2EW" or version != 1:
        raise ValueError("wrong actor format")
    header = json.loads(data[12 : 12 + n])
    raw = data[12 + n :]
    unused = "head_ooc." if route == "combat" else "head_combat."
    return {
        t["name"]: (
            t["shape"],
            raw[t["offset"] : t["offset"] + 4 * math.prod(t["shape"])],
        )
        for t in header["tensors"]
        if not t["name"].startswith(unused)
    }


def validate():
    split = [set(TEST), set(OLD_TEST), {134012500 + i for i in range(32)}] + [
        set(range(s, s + n)) for s, n in SPLITS.values()
    ]
    if len(set(TEST)) != 1000 or sum(map(len, split)) != len(set.union(*split)):
        raise ValueError("non-independent openings")
    parent = identity(PRE)
    items = {}
    for k in ("draft", "turn", "choice", "turn_clear", "choice_clear"):
        row = json.loads((OUT / k / "training.json").read_text())
        if row["trainer"] != digest(Path("g44_train.py")) or row["source"][
            "manifest"
        ] != digest(folder("train") / "complete.json"):
            raise ValueError("unverified source")
        same = "combat" if k == "draft" else "build"
        if (
            row["model"] != identity(OUT / k)
            or parent["edges"] != row["model"]["edges"]
            or active_weights(OUT / k, same) != active_weights(PRE, same)
            or row["max_error"] > 5e-4
            or row["epochs"] != 6
            or row["source"]["wins"]
            or row["source"]["full_branch_wins"]
        ):
            raise ValueError("unexpected update")
        items[k] = row
    if (
        len({encode(r["source"]) for r in items.values()}) > 1
        or sum(items[k]["menus"] for k in ("draft", "turn", "choice"))
        != items["draft"]["source"]["menus"]
    ):
        raise ValueError("menu coverage")
    return items


def graph_effect(rows, base):
    changed = 0
    for a, b in zip(rows, base, strict=True):
        if a["opening"] != b["opening"]:
            raise ValueError("different starts")
        if a["picks"] != b["picks"]:
            for u, v in zip(a["picks"], b["picks"], strict=False):
                if u != v:
                    if u[:3] != v[:3] or u[4] != v[4] or u[3] == v[3]:
                        raise ValueError("different state before first graph action")
                    changed += 1
                    break
            else:
                raise ValueError("diverged without an action change")
    return changed


def main():
    controls()
    extend()
    train = validate()
    games = {k: read(k) for k in POLICIES}
    vocab = load_vocab()
    cells = {
        k: {h: cell(rows, vocab) for h, rows in by.items()} for k, by in games.items()
    }
    marks = {
        k: {
            h: {
                **receipts(rows),
                "discard_windows": sum(
                    (Counter(r["choices44"]) for r in rows), Counter()
                ),
            }
            for h, rows in by.items()
        }
        for k, by in games.items()
    }
    pairs = [(a, "parent44") for a in games if a != "parent44"] + [
        ("joint44", "clear44"),
        ("heavy44", "joint44"),
        ("off44", "joint44"),
        ("joint44", "combat44"),
        ("joint44", "draft44"),
        ("joint44", "random44"),
        ("draft44", "shared44"),
        ("strict44", "joy44"),
        ("strict44", "random44"),
    ]
    paired = {
        a + "-" + b: {h: contrast(games[a][h], games[b][h], METRICS) for h in HEROES}
        for a, b in pairs
    }
    report = {
        "train": train,
        "locks": {k: lock(k) for k in POLICIES},
        "data": {k: digest(file(k)) for k in POLICIES},
        "cells": cells,
        "paired": paired,
        "graph_flips": {
            k: {h: graph_effect(games[k][h], games["joint44"][h]) for h in HEROES}
            for k in ("heavy44", "off44")
        },
        "receipts": marks,
    }
    Path("results/graph44.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
