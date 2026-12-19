"""Initial PPO pressure with a shuffled-return null and paired full-menu checks."""

import gzip
import json
from pathlib import Path

import numpy as np

from g6_run import graph
from g15_collect import DATA, ROLES, TRAIN, write
from g15_data import LABELS
from g15_model import signal
from g16_collect import OUT
from kg_fit import MASS


def softmax(z):
    u = np.exp(z - z.max())
    return u / u.sum()


def change(z, g, mask, weight):
    """Probability and d probability / d prior weight after mapped-mass normalization."""
    base = softmax(np.array(z) / 1.5)
    old = 0.84 * base + 0.16 / len(z)
    y = old.copy()
    d = np.zeros_like(old)
    if mask.sum() > 1:
        p = softmax((z[mask] + weight * g[mask]) / 1.5)
        m = 0.84 * base[mask].sum()
        y[mask] = m * p + 0.16 / len(z)
        d[mask] = m * p * (g[mask] - p @ g[mask]) / 1.5
    return old, y, d


def data():
    for role in ROLES:
        prices = []
        menus = []
        for i, s in enumerate(TRAIN):
            name = f"{role}-{s}"
            with gzip.open(DATA / (name + ".gz")) as f:
                game = json.loads(next(f))
            label = json.loads((LABELS / (name + ".json")).read_text())
            new = json.loads((OUT / "graph" / "labels" / (name + ".json")).read_text())
            prices.append(label["pay"])
            for p, (j, _, _, raw, x, _) in zip(game["picks"], game["kg"], strict=True):
                if len(raw) < 2:
                    continue
                mask = np.asarray(
                    [k == 17 and str(v) in graph()["targets"] for k, v in p[2]]
                )
                pair = None
                if str(j) in label["roots"]:
                    old = np.asarray(label["roots"][str(j)])
                    alt = np.asarray(new["roots"][str(j)])
                    pair = np.stack(
                        [old.mean(0), np.concatenate([old[:2], alt]).mean(0)]
                    )
                menus.append((i, p[3], np.array(raw), signal(np.array(x)), mask, pair))
        yield np.array(prices), menus


def inspect(menus, col, weight):
    a = []
    out = []
    for i, chosen, raw, g, mask, y in menus:
        p, u, d = change(raw, g, mask, weight)
        a.append(
            (i, u[chosen] / p[chosen], d[chosen] / p[chosen], np.abs(p - u).sum() * 0.5)
        )
        if y is not None:
            z = y[:, :, col]
            out.append(
                [i, *list(z @ (u - p)), *list(z @ d), float(np.ptp(u - p) > 1e-8)]
            )
    return np.array(a), np.array(out)


def ppo(a, reward, permutations):
    idx = a[:, 0].astype(int)
    ratio, dr = a[:, 1:3].T
    n = np.bincount(idx, minlength=len(reward))
    coef = -MASS[0] / (2 * len(idx))
    positive = coef * np.bincount(idx, dr * (ratio <= 1.2), minlength=len(reward))
    negative = coef * np.bincount(idx, dr * (ratio >= 0.8), minlength=len(reward))
    any_sign = coef * np.bincount(idx, dr, minlength=len(reward))
    centered = reward - reward.mean()
    x = centered[permutations]
    x = x / np.sqrt((x**2 @ n / n.sum())[:, None])
    raw = x @ any_sign
    clipped = np.maximum(x, 0) @ positive + np.minimum(x, 0) @ negative
    actual = x[0, idx]
    return {
        "menus": len(idx),
        "changed_prob": int((a[:, 3] > 1e-8).sum()),
        "outside": int(((ratio > 1.2) | (ratio < 0.8)).sum()),
        "blocked_positive": int(((actual > 0) & (ratio > 1.2)).sum()),
        "blocked_negative": int(((actual < 0) & (ratio < 0.8)).sum()),
        "unclipped": raw,
        "clipped": clipped,
    }


def summarize(x):
    return {
        "actual": float(x[0]),
        "null_mean": float(x[1:].mean()),
        "null_interval": np.quantile(x[1:], [0.025, 0.975]).tolist(),
        "null_above": float((x[1:] >= x[0]).mean()),
    }


def fork(rows):
    totals = np.zeros((len(TRAIN), 6))
    for i, *v in rows:
        totals[int(i)] += np.array([1, *v])
    rng = np.random.default_rng(728)
    sims = totals[rng.integers(len(totals), size=(5000, len(totals)))].sum(1)
    x = totals.sum(0)
    return {
        "n": int(x[0]),
        "affected": int(x[-1]),
        "per_menu": np.column_stack(
            [
                x[1:-1] / x[0],
                np.quantile(sims[:, 1:-1] / sims[:, :1], [0.025, 0.975], axis=0).T,
            ]
        ).tolist(),
    }


def main():
    source = list(data())
    out = {}
    pressure = json.loads(Path("results/graph16-pressure.json").read_text())
    for col, key in [(2, "guide"), (0, "win")]:
        result = {}
        for w in (0.0, 1.0, 3.5, 5.0, 7.0):
            rng = np.random.default_rng(316)
            parts = []
            for price, menus in source:
                perms = np.array(
                    [
                        np.arange(len(price)),
                        *[rng.permutation(len(price)) for _ in range(5000)],
                    ]
                )
                rows, roots = inspect(menus, col, w)
                parts.append((ppo(rows, price[:, col], perms), roots))
            every = {}
            for field in parts[0][0]:
                value = sum(a[field] for a, _ in parts)
                every[field] = (
                    summarize(value) if field in ("unclipped", "clipped") else value
                )
            for (a, roots), h in zip(parts, ROLES, strict=True):
                every[h] = {
                    k: summarize(v) if k in ("unclipped", "clipped") else v
                    for k, v in a.items()
                }
                every[h]["fork"] = fork(roots)
            result[str(w)] = every
            if w == 3.5 or w == 5.0 and key == "guide":
                name = key if w == 3.5 else "strong"
                reference = pressure[name]["derivative"]["all"]["ppo"]
                np.testing.assert_allclose(
                    every["clipped"]["actual"], reference, atol=1e-6
                )
            print(key, w, every["clipped"], every["unclipped"], flush=True)
        out[key] = result
    write(
        Path("results/graph16-conflict.json"),
        {
            "results": out,
            "null": "5000 whole-opening return permutations within each hero",
            "fork_columns": [
                "delta original",
                "delta graph continuation",
                "slope original",
                "slope graph continuation",
            ],
        },
    )


if __name__ == "__main__":
    main()
