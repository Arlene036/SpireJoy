"""How much of a paired gap is repeatable across policy draws?

For a pair of options let D be the payoff gap over a shared policy RNG
stream. Average D_i D_j over distinct streams i != j. Under independent
streams this estimates E[D]^2 without the within-stream noise of mean(D)^2.
The ratio to E[D^2] measures the fraction of a one-stream second moment
associated with a reproducible gap. An estimate can be negative. Results
for co-wins condition on at least two such draws and therefore do not cover
every menu. These summaries never enter training.
"""

import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from g21_collect import OUT as PREV
from g21_collect import ROLES, TRAIN, write
from g22_data import SAMPLES, validate
from g22_reward import SCORES, scores


def moments(d):
    x = np.asarray(d, dtype=np.float64)
    n = len(x)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("nonfinite or invalid shape")
    if n < 2:
        return np.zeros(4)
    xy = ((x.sum()) ** 2 - (x @ x)) / (n * (n - 1))
    return np.array([1, n, xy, (x @ x) / n])


def block(y):
    row = np.zeros((5, 4))
    for i, j in combinations(range(y.shape[1]), 2):
        both = (y[:, i, 0] == 1) & (y[:, j, 0] == 1)
        d = y[:, i] - y[:, j]
        for k in range(3):
            row[k] += moments(d[:, k])
        for k in (1, 2):
            row[k + 2] += moments(d[both, k])
    return row


def fraction(x):
    vals = x.sum(0)
    out = {
        "pairs": int(vals[0]),
        "draws": int(vals[1]),
        "openings": int((x[:, 0] > 0).sum()),
    }
    if vals[0] and vals[3] > 0:
        out.update(
            mean_squared_gap=float(vals[2] / vals[0]),
            second_moment=float(vals[3] / vals[0]),
            share=float(vals[2] / vals[3]),
        )
        idx = np.random.default_rng(2231).integers(len(x), size=(5000, len(x)))
        sample = x[idx].sum(1)
        ok = sample[:, 3] > 0
        if out["openings"] > 1 and ok.any():
            out["ci95"] = np.quantile(
                sample[ok, 2] / sample[ok, 3], [0.025, 0.975]
            ).tolist()
    return out


def main():
    validate()
    ref = json.loads(SCORES.read_text())
    train = json.loads((SAMPLES / "train.json").read_text())
    out = {}
    for h in ROLES:
        acc = np.zeros((len(TRAIN), 3, 5, 4))
        counts = np.zeros(3, dtype=int)
        for j, s in enumerate(TRAIN):
            key = f"{h}-{s}"
            with gzip.open(PREV / "start" / (key + ".gz")) as f:
                g = json.loads(f.readline())
            acts = {str(i): a - 1 for a, _, _, _, i in g["picks"]}
            for i, y in train[key].items():
                acc[j, acts[i]] += block(scores(y, ref[h]))
                counts[acts[i]] += 1
        data = out[h] = {}
        for k in range(4):
            a = acc[:, k - 1] if k else acc.sum(1)
            group = data[str(k) if k else "all"] = {
                "menus": int(counts[k - 1] if k else counts.sum())
            }
            for j, name in enumerate(
                ("W", "standard", "guide", "both_standard", "both_guide")
            ):
                v = group[name] = fraction(a[:, j])
                if name in ("W", "both_standard"):
                    print(
                        h,
                        k,
                        name,
                        v["pairs"],
                        *[round(t, 4) for t in [v["share"], *v["ci95"]]],
                    )
    write(Path("results/graph22-repeat.json"), out)


if __name__ == "__main__":
    main()
