"""Estimate fork-label reliability before training. Do not select the prior on outcomes."""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from g15_collect import OUT, ROLES, TRAIN, write
from g15_data import LABELS


def evidence(seeds=TRAIN):
    result = {}
    for h in ROLES:
        rows = Counter()
        for s in seeds:
            game = json.loads((LABELS / f"{h}-{s}.json").read_text())
            for group in game["roots"].values():
                values = np.asarray(group)
                rows.update(
                    menus=1,
                    arms=values.shape[1],
                    simulations=values.shape[1] * len(values),
                )
                for a, b in combinations(range(values.shape[1]), 2):
                    d = values[:, a] - values[:, b]
                    rows["comparisons"] += 1
                    for j, name in enumerate(("win", "old", "new")):
                        u, v = np.sign(d[:2, j].sum()), np.sign(d[2:, j].sum())
                        rows[name + "_decided"] += int(bool(u and v))
                        rows[name + "_agreed"] += int(u * v > 0)
                        rows[name + "_tied"] += int(d[:, j].sum() == 0)
                    if not d[:, 0].sum():
                        rows["equal_wins"] += 1
                        rows["reordered"] += int(d[:, 1].sum() * d[:, 2].sum() < 0)
                    rows["all_reordered"] += int(d[:, 1].sum() * d[:, 2].sum() < 0)
        result[h] = rows
    return result


if __name__ == "__main__":
    if not (OUT / "inputs.json").exists():
        raise ValueError("waiting for data")
    write(Path("results/graph15-streams.json"), evidence())
