"""Check if experience comparisons between *winning* options repeat.

Each branch is a continuation from the same prefix. We only evaluate matched
pairs when both options win in that stream. Confidence intervals resample
openings, preserving all correlated option pairs. No action labels enter PPO.
"""

import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from g21_collect import OUT, ROLES, digest, write
from g21_data import validate


def contrasts(matrix):
    x = np.asarray(matrix, dtype=float)
    if x.ndim != 3 or x.shape[0] != 2 or x.shape[2] != 3 or not np.isfinite(x).all():
        raise ValueError("need exactly two streams per option")
    wins = x[:, :, 0]
    returns = x[:, :, 2]
    if (
        not np.isin(wins, [0, 1]).all()
        or np.any(returns > wins)
        or np.any(returns < wins * 0.1)
    ):
        raise ValueError("unexpected win or payoff")
    for a, b in combinations(range(x.shape[1]), 2):
        shared = wins[:, a] * wins[:, b]
        same = wins[:, a].sum() == wins[:, b].sum()
        delta = returns[:, a] - returns[:, b]
        yield int(shared.sum()), bool(same), delta


def count(roots):
    c = Counter()
    diffs = []
    for costs in roots.values():
        c["roots"] += 1
        present = set()
        for n, same, d in contrasts(costs):
            c["pairs"] += 1
            if same and d.sum() != 0:
                c["tied_win_nonzero"] += 1
                c[f"tied_share_{n}"] += 1
            if n == 0:
                continue
            c["matched_win_pairs"] += 1
            present.add("matched")
            if n == 2:
                c["all_win_pairs"] += 1
                present.add("four_wins")
                if d[0] * d[1] != 0:
                    diffs.append(d)
                    present.add("comparable")
        c.update(present)
    return c, diffs


def summary(rows):
    c = Counter()
    paired = defaultdict(list)
    for tag, roots in rows.items():
        stats, diffs = count(roots)
        c.update(stats)
        if diffs:
            paired[tag].extend(diffs)
    out = {"counts": dict(c), "seeds": len(rows), "informative_seeds": len(paired)}
    if not paired:
        return out
    # Each seed contributes sufficient statistics. Calculate both pair-weighted
    # and seed-weighted sign agreement; these are descriptive, conditional on four wins.
    stats = []
    for group in paired.values():
        a, b = np.array(group).T
        stats.append(
            [
                len(group),
                int((a * b > 0).sum()),
                float(np.mean(a * b > 0)),
                float(a @ b),
                float(a @ a),
                float(b @ b),
            ]
        )

    def aggregate(v):
        n, k, p, xy, xx, yy = np.moveaxis(v.sum(axis=-2), -1, 0)
        return np.stack([k / n, p / v.shape[-2], xy / np.sqrt(xx * yy)], axis=-1)

    x = np.array(stats)
    point = aggregate(x)
    out.update(
        pairs=int(x[:, 0].sum()),
        agree=int(x[:, 1].sum()),
        metrics=["agreement_pair", "agreement_seed", "uncentered_correlation"],
        mean=point.tolist(),
    )
    if len(stats) > 1:
        take = np.random.default_rng(2186).integers(len(x), size=(5000, len(x)))
        out["ci95"] = np.quantile(aggregate(x[take]), [0.025, 0.975], axis=0).tolist()
    return out


def main(arms):
    results = {}
    for k in arms:
        validate(k)
        p = OUT / k / "labels.json"
        labels = json.loads(p.read_text())
        result = {"source": digest(p)}
        for h in ROLES:
            report = summary(
                {
                    key: g["roots"]
                    for key, g in labels.items()
                    if key.startswith(h + "-")
                }
            )
            print(
                k,
                h,
                report["counts"],
                report.get("agree"),
                report.get("mean"),
                report.get("ci95"),
            )
            result[h] = report
        results[k] = result
    write(Path("results/graph21-reliability-" + "-".join(arms) + ".json"), results)


if __name__ == "__main__":
    main(sys.argv[1:] or ["start", "fresh", "winfresh"])
