"""Matched suffix comparisons. Resample openings, never individual decisions."""

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from g16_collect import ROLES, TRAIN, write
from g16_data import records

MODES = ("graph", "both", "combat", "flat")


def interval(d):
    rng = np.random.default_rng(23016)
    keys = np.asarray(d, float)
    draws = keys[rng.integers(len(keys), size=(5000, len(keys)))].sum(1)
    point = keys.sum(0)
    lo, hi = np.quantile(draws[:, 1:] / draws[:, :1], [0.025, 0.975], axis=0)
    return np.stack([point[1:] / point[0], lo, hi], axis=1).tolist()


def audit():
    arms = {}
    for mode in MODES:
        by_role = {h: Counter() for h in ROLES}
        by_key = {}
        for k, stats, roots in records(mode):
            c = by_role[ROLES[k[0]]]
            c.update(stats)
            by_key[k] = roots
            for a, b in roots.values():
                old, new = a[2:], b
                replacement = np.concatenate([a[:2], b])
                c.update(
                    roots=1,
                    options=b.shape[1],
                    branches=b.shape[1] * 2,
                    wins=int(new[..., 0].sum()),
                    base_wins=int(old[..., 0].sum()),
                    joy_sum=float(new[..., 2].sum()),
                    base_joy_sum=float(old[..., 2].sum()),
                    different_winners=int((old[..., 0] != new[..., 0]).sum()),
                    different_top=int(
                        np.argmax(a[:, :, 2].sum(0))
                        != np.argmax(replacement[:, :, 2].sum(0))
                    ),
                )
                for i, j in combinations(range(b.shape[1]), 2):
                    u, v = (a[:, i, 2] - a[:, j, 2]).reshape(2, 2).sum(1)
                    r = (b[:, i, 2] - b[:, j, 2]).sum()
                    c.update(
                        pairs=1,
                        decided=int(u * r != 0),
                        agree=int(u * r > 0),
                        old_decided=int(u * v != 0),
                        old_agree=int(u * v > 0),
                        flipped=int((u + v) * (u + r) < 0),
                    )
        arms[mode] = {"summary": by_role, "rows": by_key}
    effects = {}
    for h, role in enumerate(ROLES):
        contrasts = {}
        for s in TRAIN:
            key = (h, s)
            ys = {}
            for mode, arm in arms.items():
                d = arm["rows"][key]
                ys[mode] = np.concatenate([b for a, b in d.values()], axis=1).reshape(
                    -1, 3
                )[:, [0, 2]]
                if mode == "graph":
                    ys["old"] = np.concatenate(
                        [a[2:] for a, b in d.values()], axis=1
                    ).reshape(-1, 3)[:, [0, 2]]
            for k, v in {
                "graph-old": ys["graph"] - ys["old"],
                "graph-flat": ys["graph"] - ys["flat"],
                "combat-old": ys["combat"] - ys["old"],
                "both-combat": ys["both"] - ys["combat"],
                "both-graph": ys["both"] - ys["graph"],
                "both-old": ys["both"] - ys["old"],
                "interaction": ys["both"] - ys["graph"] - ys["combat"] + ys["old"],
            }.items():
                contrasts.setdefault(k, []).append([len(v), *v.sum(0)])
        effects[role] = {k: interval(d) for k, d in contrasts.items()}
    return {
        "modes": {k: r["summary"] for k, r in arms.items()},
        "contrasts": effects,
        "columns": ["win", "JoyRM17"],
        "interval": "paired opening bootstrap, 5000 resamples, 95%",
    }


if __name__ == "__main__":
    result = audit()
    write(Path("results/graph16-suffix.json"), result)
    print(result["contrasts"])
