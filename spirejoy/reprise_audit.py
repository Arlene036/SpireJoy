"""Select from three simulated streams. Score the unseen fourth with fixed endpoints."""

from collections import defaultdict
from itertools import combinations

import numpy as np

from replica_probe import BLOCKS, group
from reprise_reward import Reprise, normalize, observe
from v9_collect import ROLES, read

COLUMNS = ("win", "accord", "reprise", "index", "fixed", "high")
ORDERS = ("win", "accord", "reprise", "high")


def grids(role):
    rule = Reprise(role)
    for block, starts in enumerate(BLOCKS):
        directory, _ = group(block)
        for s in starts:
            _, *rows = read(directory / f"{role}-{s}.gz")
            tables = {}
            for g in rows:
                i, act, stream, a, n = g["fork"]
                y = tables.setdefault((i, act), np.full((4, n, len(COLUMNS)), np.nan))
                if (
                    y.shape[1] != n
                    or not (0 <= a < n and 0 <= stream < 4)
                    or np.isfinite(y[stream, a, 0])
                ):
                    raise ValueError("unmatched alternative")
                w = int(g["won"])
                base = rule.base.target(g)
                old = rule.parent.target(g)
                index = normalize(observe(g)[0], rule.q)
                y[stream, a] = [
                    w,
                    0.2 * w + 0.8 * old,
                    0.2 * w + 0.4 * (old + index),
                    index,
                    base,
                    int(w and base >= rule.base.reference["cut"]),
                ]
            for (i, act), y in tables.items():
                if not np.isfinite(y).all():
                    raise ValueError("missing continuation")
                yield s, act, y


def folds(y, order):
    if len(y) != 4 or y.shape[1] < 2 or not np.isfinite(y).all():
        raise ValueError("expected matched streams")
    j = COLUMNS.index(order)
    out = []
    for t, held in enumerate(y):
        train = np.delete(y, t, axis=0).mean(0)
        best = train[:, j] == train[:, j].max()
        out.append(
            np.r_[
                train[best, j].mean() - train[:, j].mean(),
                held[best].mean(0) - held.mean(0),
            ]
        )
    return np.mean(out, axis=0)


def audit():
    data = {}
    for role in ROLES:
        panels = list(grids(role))
        result = data[role] = {"menus": len(panels), "streams": 4, "contrasts": {}}
        # Concentration of useful same-outcome comparisons, irrespective of the scorer.
        agree = conflict = total = high_only = low_only = both = neither = 0
        for _, _, y in panels:
            for row in y:
                win = row[row[:, 0] > 0]
                total += len(win)
                both += int(((win[:, 3] > 0) & (win[:, 5] > 0)).sum())
                high_only += int(((win[:, 3] == 0) & (win[:, 5] > 0)).sum())
                low_only += int(((win[:, 3] > 0) & (win[:, 5] == 0)).sum())
                neither += int(((win[:, 3] == 0) & (win[:, 5] == 0)).sum())
                for a, b in combinations(win, 2):
                    sense = (a[3] - b[3]) * (a[4] - b[4])
                    conflict += int(sense < 0)
                    agree += int(sense > 0)
        result.update(
            winning_suffixes=total,
            high_repeat=both,
            high_only=high_only,
            repeat_only=low_only,
            neither=neither,
            concordant=agree,
            opposed=conflict,
        )
        for order in ORDERS:
            starts = defaultdict(list)
            for s, _, y in panels:
                starts[s].append(folds(y, order))
            sums = np.stack([np.sum(v, axis=0) for v in starts.values()])
            n = np.array([len(v) for v in starts.values()])
            ids = np.random.default_rng(96171).integers(len(n), size=(5000, len(n)))
            mean = sums.sum(0) / n.sum()
            interval = np.quantile(
                sums[ids].sum(1) / n[ids].sum(1)[:, None], [0.025, 0.975], axis=0
            )
            result["contrasts"][order] = {
                k: {"mean": float(mean[i]), "interval": interval[:, i].tolist()}
                for i, k in enumerate(("fit", *COLUMNS))
            }
    return data


if __name__ == "__main__":
    import json

    print(json.dumps(audit(), indent=2, allow_nan=False))
