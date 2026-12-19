"""Test disputed graph suggestions and label stability on eight additional policy streams.

One root per sampled training opening, picked without reference to its outcome.
Simulated retests are kept outside both the learner and the independent A10 panel.
"""

import gzip
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g18_retest as ret
from g6_run import graph
from g15_model import signal
from g16_conflict import change
from g16_overlap import PACKAGE
from g17_reliability import conflict
from g18_collect import ROLES, TRAIN, WEIGHT, choose, digest, write
from g18_data import manifest, receipt
from g19_fit import agreement
from g19_run import OUT

DIR = OUT / "retest"
COUNT = 24


def select(h):
    rng = np.random.default_rng([1901, ROLES.index(h)])
    targets = graph()["targets"]
    pool = []
    for s in TRAIN:
        path = ret.OUT / "guide" / f"{h}-{s}.gz"
        with gzip.open(path) as f:
            g = json.loads(next(f))
        roots = choose(g, h, s)
        valid = []
        for p, (i, _, _, raw, x, _) in zip(g["picks"], g["kg"], strict=True):
            if p[-1] != i:
                raise ValueError("unaligned menu")
            if i not in roots:
                continue
            mask = np.array([k == 17 and str(v) in targets for k, v in p[2]])
            u = signal(np.array(x))
            z = np.array(raw)
            diff = conflict(z, u, mask)
            if diff is not None:
                a, b, _ = change(z, u, mask, WEIGHT)
                _, c, _ = change(z, u, mask, 2 * WEIGHT)
                valid.append((s, i, diff, b - a, c - b))
        if valid:
            pool.append(valid[rng.integers(len(valid))])
    subset = rng.choice(len(pool), COUNT, replace=False)
    return len(pool), [pool[j] for j in subset]


def measures(prior, y, diff, base, extra):
    original = prior[:, :, 2]
    a, c = original[:, :, None] - original[:, None, :]
    weight = np.maximum(0, original.mean(0)[:, None] - original.mean(0)[None, :])
    post = weight * agreement(a, c)
    v = y[:, :, 2].mean(0)
    payout = v[:, None] - v[None, :]
    row = {
        "pairs": np.count_nonzero(weight),
        "mass": weight.sum(),
        "weighted": post.sum(),
        "gap": np.sum(weight * payout),
        "shrunk_gap": np.sum(post * payout),
        "original": float(original.mean(0) @ diff),
    }
    for label, d in [("top", diff), ("prior", base), ("double", extra)]:
        for k, j in (("reward", 2), ("win", 0)):
            row[label + "_" + k] = float((y[:, :, j] @ d).mean())
    return row


def summarize(by):
    keys = list(by)
    idx = np.random.default_rng(1902).integers(0, COUNT, (5000, COUNT))

    def estimate(name):
        s = np.array([[r[name] for r in by[h]] for h in keys])
        point = s.sum()
        # One sampled menu per opening. Report heroes independently.
        return np.r_[point, s[:, idx].sum((0, 2))]

    def ci(z):
        if not np.isfinite(z).all():
            raise ValueError("undefined bootstrap")
        return [float(z[0]), *np.quantile(z[1:], [0.025, 0.975]).tolist()]

    result = {"menus": len(by) * COUNT, "pairs": int(estimate("pairs")[0])}
    for metric in (
        "original",
        "top_reward",
        "top_win",
        "prior_reward",
        "prior_win",
        "double_reward",
        "double_win",
    ):
        result[metric] = ci(estimate(metric) / result["menus"])
    a = estimate("gap") / estimate("mass")
    b = estimate("shrunk_gap") / estimate("weighted")
    result.update(pair_prior=ci(a), pair_post=ci(b), pair_delta=ci(b - a))
    return result


def main(jobs):
    DIR.mkdir(exist_ok=True)
    if manifest("guide") != json.loads(receipt("guide").read_text())["inputs"]:
        raise ValueError("stale training labels")
    seal = json.loads((ret.DIR / "seal.json").read_text())
    if (
        digest(ret.EXE) != seal["binary"]
        or digest(ret.SOURCE) != seal["source"]
        or digest(Path(ret.__file__)) != seal["code"]
    ):
        raise ValueError("unverified retest worker")
    data = {h: select(h) for h in ROLES}
    todo = [("guide", h, s, [i]) for h, (_, rows) in data.items() for s, i, *_ in rows]
    write(
        DIR / "selection.json",
        {
            "tasks": [list(x) for x in todo],
            "scorer": digest(PACKAGE),
            "code": digest(Path(__file__)),
            "worker": seal["binary"],
            "salt": ret.SALT,
            "streams": ret.N,
        },
    )
    labels = json.loads((ret.OUT / "guide" / "labels.json").read_text())
    results = {h: [] for h in ROLES}
    checks = branches = 0
    with patch.object(ret, "DIR", DIR), ThreadPoolExecutor(jobs) as pool:
        for (_, h, s, [i]), (z, n) in zip(
            todo, pool.map(ret.records, todo), strict=True
        ):
            _, idx, *info = data[h][1][len(results[h])]
            prior = np.asarray(labels[f"{h}-{s}"]["roots"][str(i)])
            y = np.asarray(z[str(i)])
            if idx != i or y.shape != (ret.N, *prior.shape[1:]):
                raise ValueError("incomplete comparison")
            results[h].append(measures(prior, y, *info))
            checks += n
            branches += ret.N * y.shape[1]
    write(
        Path("results/graph19-retest.json"),
        {
            "selection": digest(DIR / "selection.json"),
            "pool": {h: t[0] for h, t in data.items()},
            "checks": checks,
            "branches": branches,
            "by_hero": {h: summarize({h: r}) for h, r in results.items()},
        },
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
