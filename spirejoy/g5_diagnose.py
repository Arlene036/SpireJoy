"""Evaluate every named offer after training. No outcomes or pick labels enter the model."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from g5_evidence import selected
from g5_run import audit, check, offsets, support
from kg_rank import rank
from kg_run import EVAL, ROLES, inputs, read, write

DETAIL = Path("results/graph5-offers.json")


def describe(g):
    audit(g, "both", False)
    graph = inputs()
    for p, (_, deck, delta, raw) in zip(g["picks"], g["kg"], strict=True):
        act, _, offers, c, _ = p
        z = np.asarray(raw, np.float32)
        base = int(z.argmax())
        d = np.asarray(delta, np.float32)
        forward = offsets(deck, offers, graph, act, "forward")
        same = rank(z, forward, offers, False)
        # Scaling both columns equally cannot fix an ordering in the wrong direction.
        strong = int(rank(z, d * 2, offers, False).argmax())
        seen = set()
        for i, (kind, vid) in enumerate(offers):
            name = graph["targets"].get(str(vid))
            if kind != 17 or not name or name in seen:
                continue
            seen.add(name)
            idx = [j for j, (k, v) in enumerate(offers) if k == 17 and v == vid]
            best = max(idx, key=lambda j: float(z[j]))
            taken = int(selected(p) == name)
            skipped = offers[c][0] == 18
            if taken:
                cause = "taken"
            elif skipped:
                cause = "skip"
            elif d[best] <= d[c] + 1e-6:
                cause = "no_advantage"
            else:
                cause = "raw_gap"
            yield (
                name.removesuffix("_CARD"),
                {
                    cause: 1,
                    "menus": 1,
                    "positive": int(d[best] > 0),
                    "existing_support": int(support(deck, name, graph) > 0),
                    "without": int(base in idx),
                    "forward": int(int(same.argmax()) in idx),
                    "twice": int(strong in idx),
                    "act1": int(act == 1),
                    "act1_taken": int(act == 1) * taken,
                },
            )


def main():
    src = check("both5", "both", False)
    reference = json.loads(Path("runs/g5/both.json").read_text())
    data = {}
    for h in ROLES:
        group = defaultdict(Counter)
        for s in EVAL:
            game = read(src / f"{h}-{s}.gz")[0]
            for name, obs in describe(game):
                group[name].update(obs)
        for k, expect in reference[h]["picks"].items():
            m = group[k]
            if [m["taken"], m["menus"]] != expect:
                raise ValueError("menu mismatch")
            print(
                k,
                *[
                    m[j]
                    for j in (
                        "menus",
                        "taken",
                        "skip",
                        "positive",
                        "existing_support",
                        "no_advantage",
                        "raw_gap",
                        "twice",
                    )
                ],
            )
        data[h] = group
    write(DETAIL, data)


if __name__ == "__main__":
    main()
