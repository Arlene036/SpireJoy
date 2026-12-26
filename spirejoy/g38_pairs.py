"""Robust pair selection from matched terminal outcomes. No access to action identities."""

from collections import Counter
from itertools import combinations

import numpy as np


def comparisons(q):
    if q.ndim != 2 or len(q) != 3 or q.shape[1] < 2 or not np.isfinite(q).all():
        raise ValueError("three complete continuation streams required")
    for i, j in combinations(range(q.shape[1]), 2):
        gap = q[:, i] - q[:, j]
        pos = int((gap > 1e-9).sum())
        neg = int((gap < -1e-9).sum())
        if pos >= 2 and neg == 0:
            yield i, j, float(gap.mean())
        if neg >= 2 and pos == 0:
            yield j, i, float(-gap.mean())


def panel_targets(rollouts, temp):
    pairs = []
    stats = Counter()
    selected = []
    for _, rows in rollouts:
        for r in rows:
            if "trials" not in r:
                continue
            q = np.array(
                [
                    [(v["joy"] + v["won"]) * 0.5 for v in stream]
                    for stream in r["trials"]
                ]
            )
            z = np.array(r["logits"], dtype=float)
            if q.shape != (3, len(z)):
                raise ValueError("mismatched prices")
            old = np.exp(z - z.max())
            old /= old.sum()
            avg = q.mean(0)
            # Magnitude of the unassisted sweep's score derivative at the behavior policy.
            grad = np.abs(old * (avg - old @ avg)) / temp
            winners = list(comparisons(q))
            stats.update(
                menus=1,
                possible=len(z) * (len(z) - 1) // 2,
                pairs=len(winners),
                priced=int(bool(winners)),
            )
            if not winners:
                continue
            for hi, lo, margin in winners:
                scale = min(1.0, margin / 0.04)
                diff = (z[hi] - z[lo]) * temp
                pair_grad = float(
                    scale * 0.5 / (1 + np.exp(np.clip(0.5 * diff, -80, 80)))
                )
                key = "rare" if old[hi] < 0.01 else "common"
                stats[key] += 1
                stats[key + "_sweep"] += float(grad[hi])
                stats[key + "_pair"] += pair_grad
                stats["reversed"] += int(diff < 0)
                pairs.append((len(selected), hi, lo, scale))
            selected.append(r)
    return selected, pairs, dict(stats)
