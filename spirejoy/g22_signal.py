"""Does a draft preference transfer to new streams and to greedy continuation?

The fit streams are never selected by result. Sign comparisons among common
wins condition on survival. Menu values instead count every run, including
losses and tied rankings. Both resample entire opening clusters.
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from g21_collect import ROLES, TRAIN, digest, write
from g22_data import RESULT, SAMPLES, validate
from g22_reward import ARMS, SCORES, calibrate, scores


def paired(a, b, nmin=1):
    """One record per pair of legal options, retaining only paired wins."""
    if a.shape[1:] != b.shape[1:] or min(len(a), len(b)) < nmin:
        raise ValueError("incompatible panels")
    result = []
    for i, j in combinations(range(a.shape[1]), 2):
        delta = []
        for batch in (a, b):
            both = (batch[:, i, 0] * batch[:, j, 0]) == 1
            if both.sum() < nmin:
                break
            d = (batch[both, i, 1] - batch[both, j, 1]).mean()
            if abs(d) < 1e-10:
                break
            delta.append(d)
        if len(delta) == 2:
            d, q = delta
            result.append([1, int(d * q > 0), abs(d), np.sign(d) * q])
    return np.sum(result, axis=0) if result else np.zeros(4)


def choose(a, b, arm):
    """Returns of the best option on A minus a uniform draw, evaluated on B."""
    x = a.mean(0)[:, arm]
    best = np.isclose(x, x.max(), rtol=0, atol=1e-10)
    v = b.mean(0)
    return np.r_[float(not best.all()), x.max() - x.mean(), v[best].mean(0) - v.mean(0)]


def cluster(rows, *, ratios=False):
    values = np.asarray(rows, dtype=float)
    take = np.random.default_rng(22012).integers(len(values), size=(5000, len(values)))

    def estimate(x):
        t = x.sum(-2)
        if not ratios:
            return t / x.shape[-2]
        return t[..., 1:] / np.where(t[..., :1] > 0, t[..., :1], np.nan)

    out = {"openings": len(rows)}
    if ratios:
        out.update(
            pairs=int(values[:, 0].sum()),
            agree=int(values[:, 1].sum()),
            eligible=int((values[:, 0] > 0).sum()),
        )
        if not out["eligible"]:
            return out
    out["est"] = estimate(values).tolist()
    if (not ratios and len(values) > 1) or (ratios and out["eligible"] > 1):
        out["ci95"] = np.nanquantile(
            estimate(values[take]), [0.025, 0.975], axis=0
        ).tolist()
    return out


def analyze(items):
    report = {"common_wins": {}, "vs_uniform": {}}
    for n in (1, 2, 4, 8):
        # Fixed order. The first 4 vs last 4 contrast has no shared random streams.
        deploy = n == 8
        blocks = [
            [(v[:n], g[None] if deploy else v[4 : 4 + n]) for v, g in menus]
            for menus in items
        ]
        for minimum in [1, 2] if n == 4 else [1]:
            report["common_wins"][f"{n}_min{minimum}"] = cluster(
                [
                    sum((paired(a, b, minimum) for a, b in group), np.zeros(4))
                    for group in blocks
                ],
                ratios=True,
            )
        by_arm = []
        for k, name in enumerate(ARMS):
            rows = np.array(
                [np.mean([choose(a, b, k) for a, b in group], 0) for group in blocks]
            )
            report["vs_uniform"][f"{n}_{name}"] = cluster(rows)
            by_arm.append(rows)
        for idx in (0, 1):
            report["vs_uniform"][f"{n}_guide_minus_{ARMS[idx]}"] = cluster(
                (by_arm[2] - by_arm[idx])[:, 2:]
            )
    return report


def main():
    validate()
    ref = calibrate()
    train, greedy = [
        json.loads((SAMPLES / (key + ".json")).read_text())
        for key in ("train", "greedy")
    ]
    report = {
        "source": digest(RESULT),
        "calibration": digest(SCORES),
        "code": digest(Path(__file__)),
        "common_columns": ["agreement", "in_sample_abs_gap", "signed_transfer"],
        "selection_columns": [
            "differentiated",
            "in_sample_gain",
            "W",
            "standard",
            "guide",
        ],
        "comparison_columns": ["W", "standard", "guide"],
    }
    for h in ROLES:
        items = []
        for s in TRAIN:
            tag = f"{h}-{s}"
            group = []
            for i, y in train[tag].items():
                v, g = scores(y, ref[h]), scores(greedy[tag][i], ref[h])
                if v.shape != (8, len(g), 3) or len(g) < 2:
                    raise ValueError("bad continuation panel")
                group.append((v, g))
            if not group:
                raise ValueError("empty opening")
            items.append(group)
        report[h] = analyze(items)
        print(h, report[h]["common_wins"]["4_min1"], flush=True)
    write(Path("results/graph22-signal.json"), report)


if __name__ == "__main__":
    main()
