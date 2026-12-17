"""Split-four diagnostic. Use two simulated continuations to choose and two to verify."""

import json
from collections import Counter
from itertools import combinations

import numpy as np

from replica_probe import BLOCKS, ROLES, ROOT, checked_predictions, digest, records


def stable_edges(y, power):
    """Select without touching test streams. Count ties as non-confirmations."""
    if y.ndim != 3 or y.shape[0] != 4 or y.shape[-1] != 2 or not np.isfinite(y).all():
        raise ValueError("need four complete paired streams")
    w, j = y[:, :, 0], y[:, :, 1]
    if not np.isin(w, [0, 1]).all() or (j < 0).any() or (j > w).any():
        raise ValueError("invalid terminal target")
    u = w if power == 0 else 0.2 * w + 0.8 * j**power
    for train in combinations(range(4), 2):
        test = [i for i in range(4) if i not in train]
        src = u[list(train)]
        # No filtering or ranking with test outcomes.
        delta = src[:, :, None] - src[:, None, :]
        a, b = np.nonzero((delta > 0).all(0) & (delta.mean(0) >= 0.1 - 1e-12))
        for i, k in zip(a, b, strict=True):
            gap = u[test, i] - u[test, k]
            yield {
                "preferred": int(i),
                "other": int(k),
                "two_training_wins_each": bool(w[list(train)][:, [i, k]].all()),
                "train_gap": float(delta[:, i, k].mean()),
                "test_gap": float(gap.mean()),
                "consistent": bool((gap > 0).all()),
                "both_win_again": bool(w[test][:, [i, k]].all()),
            }


def measure(items, power):
    groups = {"all": Counter(), "training_wins": Counter()}
    seen = {k: set() for k in groups}
    for m, (_, _, y, _) in enumerate(items):
        for r in stable_edges(y, power):
            for group, s in groups.items():
                if group == "training_wins" and not r["two_training_wins_each"]:
                    continue
                seen[group].add(m)
                s["edges"] += 1
                s["positive_mean"] += int(r["test_gap"] > 0)
                s["both_positive"] += int(r["consistent"])
                s["both_win_again"] += int(r["both_win_again"])
                s["zero_mean"] += int(r["test_gap"] == 0)
                s["fit_sum"] += r["train_gap"]
                s["hidden_sum"] += r["test_gap"]
    return {k: dict(g, distinct_menus=len(seen[k])) for k, g in groups.items()}


def report(ids):
    for i in ids:
        checked_predictions(i)
    items = [t for i in ids for t in records(i)]
    result = {
        "answers": [digest(ROOT / f"answers{i}.json") for i in ids],
        "menus": len(items),
    }
    for role in (*ROLES, "pooled"):
        subset = [t for t in items if role == "pooled" or t[0] == role]
        result[role] = {
            name: measure(subset, p)
            for name, p in [("win", 0), ("linear", 1), ("cubic", 3)]
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(list(range(len(BLOCKS)))), indent=2, allow_nan=False))
