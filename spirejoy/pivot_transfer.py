"""In-sample fit to the extra openings. Contrast with the separate archived test."""

from collections import Counter
from itertools import combinations

import numpy as np

from duet_reward import Duet
from pivot_extend import EXTRA, schedule, verify
from pivot_trial import FIXED, NEW, actors
from replica_probe import scores
from v9_collect import ROLES, read
from v9_data import decode


def summary(y, pre, post):
    """Count ordered choices and winning pairs without conditioning on a selected pick."""
    y, pre, post = map(np.asarray, (y, pre, post))
    if (
        y.shape != pre.shape
        or y.shape != post.shape
        or y.ndim != 1
        or len(y) < 2
        or not np.isfinite([y, pre, post]).all()
        or not ((0 <= y) & (y <= 1)).all()
    ):
        raise ValueError("unmatched predictions")
    wins = np.flatnonzero(y > 0)
    a, b = np.argmax(pre), np.argmax(post)
    d = Counter(
        menus=1,
        attempts=len(y),
        wins=len(wins),
        all_win=int(len(wins) == len(y)),
        multiple=int(len(wins) >= 2),
        changed=int(a != b),
        best_before=int(y[a] > 0 and y[a] == y.max()),
        best_after=int(y[b] > 0 and y[b] == y.max()),
        quality_before=float(y[a]),
        quality_after=float(y[b]),
    )
    for i, j in combinations(wins, 2):
        if y[i] != y[j]:
            d["pairs"] += 1
            for key, s in (("before", pre), ("after", post)):
                d[key] += int((y[i] - y[j]) * (s[i] - s[j]) > 0)
    return d


def audit():
    import torch

    from v8_model import read_policy

    torch.set_num_threads(2)
    roots, _, mains = schedule()
    verify(roots, mains)
    panels = []
    for key, i in sorted(roots.items()):
        role = key.split("-")[0]
        p = EXTRA / (key + ".gz")
        (r,) = [entry for entry in decode(p.with_suffix(".bin")) if entry["index"] == i]
        panels.append((role, r, p))
    # Predict on public rows before opening continuations for scoring.
    preds = {
        tag: scores(read_policy(actors(tag)[2])[0].eval(), [r for _, r, _ in panels])
        for tag in (*FIXED, *NEW)
    }
    result = {k: {a: Counter() for a in NEW} for k in ROLES}
    for j, (role, r, p) in enumerate(panels):
        _, *branches = read(p)
        rule = Duet(role)
        values = [
            0.2 * int(g["won"]) + 0.8 * rule.target(g)
            for g in sorted(branches, key=lambda g: g["fork"][3])
        ]
        for old, new in zip(FIXED, NEW, strict=True):
            result[role][new].update(summary(values, preds[old][j], preds[new][j]))
    return result
