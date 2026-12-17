"""Inspect changed first choices on the frozen panel. Keep game records local."""

import gzip
import json
from collections import Counter

import torch

from v8_fork import TEST, path
from v8_fork_replay import predict, screens
from v8_model import N, read_policy
from v9_collect import ROLES, weights
from v94_run import CONTROL, MODEL, OUT


def describe(r):
    from v2_blind import entity

    c = N.C
    deck = Counter()
    relics = []

    def card(i):
        return entity(int(r["cat"][i, c.XC["X_ID_MAIN"]])) + (
            "+" if r["cat"][i, c.SCTX_SLOTS.index("upgraded")] == 1 else ""
        )

    for i, section in enumerate(r["sec"]):
        if section == c.SEC["DECK"]:
            deck[card(i)] += round(5 * float(r["cont"][i, c.SCTX_C["COUNT"]]))
        if section == c.SEC["RELIC"]:
            relics.append(entity(int(r["cat"][i, c.XC["X_ID_MAIN"]])))
    options = [
        card(r["cls_tok"][j])
        if kind == 17
        else "跳过"
        if kind == 18
        else f"action {kind}"
        for j, (kind, _) in enumerate(r["opts"])
    ]
    return {
        "act": r["act"],
        "floor": r["floor"],
        "deck_size": sum(deck.values()),
        "deck": deck,
        "relics": relics,
        "offers": options,
        "choices": {label: options[r[label]] for label in ("before", "after")},
        "probabilities": {label: r[label + "_p"] for label in ("before", "after")},
    }


def inspect(before, after, root, label):
    nets = {
        k: read_policy(weights(folder)[0])[0]
        for k, folder in [("before", before), ("after", after)]
    }
    check = json.loads((root / "menus.json").read_text())
    notes = {}
    for role in ROLES:
        rows = []
        for s in TEST:
            p = path("fork", role, s)
            with gzip.open(p) as f:
                g = json.load(f)
            rows.extend(
                dict(row, floor=pick[0])
                for row, pick in zip(
                    screens(p.with_suffix(".screens.gz"), g), g["picks"], strict=True
                )
            )
        predict(nets, rows)
        notes[role] = [describe(r) for r in rows if r["before"] != r["after"]]
        summary = check[role]["policies"][label]
        if summary["changed"] != len(notes[role]) or summary["menus"] != len(rows):
            raise ValueError("panel mismatch")
    (root / "switches.json").write_text(
        json.dumps(notes, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    inspect(CONTROL / "V9", MODEL, OUT, "V9.4")
