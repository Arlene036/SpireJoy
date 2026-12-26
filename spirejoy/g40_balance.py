"""Additional cross entropy on all legal choices. No option identity in the target."""

import math
from statistics import mean, stdev

import torch

from g26_model import batch
from g37_credit import adjust
from joyrm.scratch27 import reward


def target(trials, alpha, flat=False):
    n = len(trials[0])
    if n < 2 or len(trials) != 3 or any(len(t) != n for t in trials):
        raise ValueError("incomplete sweep")
    paired = []
    for t in trials:
        q = [reward(adjust(r, alpha), "joint") for r in t]
        center = mean(q)
        paired.append([u - center for u in q])
    return torch.tensor(
        [
            0.0
            if flat
            else max(-2, min(2, mean(t) / (0.025 + stdev(t) / math.sqrt(3))))
            for t in zip(*paired, strict=True)
        ],
        dtype=torch.float32,
    ).softmax(0)


def balance(episodes, alpha, arm):
    rows = [r for _, path in episodes for r in path if "trials" in r]
    if not rows:
        return None, {}
    b, e, z, m = batch(rows)
    goal = torch.zeros_like(z)
    for i, r in enumerate(rows):
        goal[i, : r["n_classes"]] = target(r["trials"], alpha, arm == "flat")
    prob = z.softmax(1)
    cold = m & (prob < 0.001)
    return (b, e, z, m, goal), {
        "menus": len(rows),
        "cold": int(cold.sum()),
        "mass": float(prob[cold].sum()),
        "desired": float(goal[cold].sum()),
        "cold_best": int(
            (
                cold
                & (goal == goal.max(1, keepdim=True).values)
                & (goal > 1 / m.sum(1, keepdim=True))
            ).sum()
        ),
    }
