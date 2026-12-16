"""Measure how well action contrasts transfer across continuation rules and starts."""

import json
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import torch

from v2_train import digest
from v4_train import AGENT, fingerprint, guard, sample
from v6_scale import balanced
from v7_data import OUT
from v7_train import build, datasets, fit, targets


def compare(x):
    """One pair of utility vectors per menu. Ties get fractional credit."""
    count = Counter()
    metrics = defaultdict(list)
    for win, values in x:
        count["menus"] += 1
        count["pairs"] += win.shape[-1]
        count["win_flips"] += int((win[0] != win[1]).sum())
        count["two_robust"] += int((win[0] * win[1]).sum() >= 2)
        count["none_robust"] += int((win[0] * win[1]).sum() == 0)
        count["all_robust"] += int(win.all())
        count["same_utility_vector"] += int(np.array_equal(values[0], values[1]))
        for a, b in [values, values[::-1]]:
            metrics["same_mode_optimum"].append(a.max())
            metrics["other_mode_top"].append(b[a == a.max()].mean())
            metrics["uniform"].append(b.mean())
            metrics["cross_moment"].append(np.mean((a - a.mean()) * (b - b.mean())))
            metrics["variance"].append(a.var())
    count.update({k: float(np.mean(v)) for k, v in metrics.items()})
    return dict(count)


def report():
    sys.addaudithook(guard)
    torch.set_num_threads(1)
    model = build()
    source = fingerprint(balanced())
    consistency = defaultdict(list)
    legacy = []
    dev = []
    for c, held, j, groups in datasets(source, digest(AGENT), [], defaultdict(Counter)):
        d = groups[0][0]
        p = d["path"][j]
        with torch.no_grad():
            x, own, *_ = model.components(sample(d, j))
        item = sample(d, j)
        y = torch.tensor(
            [[targets(e, p["seen"]) for e in group] for group in groups],
            dtype=torch.float32,
        )
        if len(groups) > 1:
            consistency[c].append((y[:, :, 0].numpy(), y[:, :, 3].numpy()))
        if not held:
            row = (x, y.mean(0), own, item[-1], item[2][item[3]], c)
            if len(groups) == 1:
                legacy.append(row)
            else:
                dev.append((d["seed"], row))
    out = {
        "source": source,
        "repeatability": {c: compare(rows) for c, rows in consistency.items()},
    }
    # Same start for both roles always stays in the same fold. No score selection.
    keys = sorted({s for s, _ in dev})
    random.Random(7171).shuffle(keys)
    buckets = {s: j % 5 for j, s in enumerate(keys)}
    data = []
    for fold in range(5):
        torch.manual_seed(7051)
        random.seed(7052)
        m = build()
        fit(m, legacy + [row for s, row in dev if buckets[s] != fold])
        with torch.no_grad():
            for s, (x, y, own, b, kinds, c) in dev:
                if buckets[s] != fold:
                    continue
                _, g = m.planner(x)
                u = y[:, 3] - y[:, 3].mean()
                delta = (g - u).square().mean() - u.square().mean()
                data.append((s, float(u.square().mean()), float(delta)))
    keys, _, diffs = zip(*data, strict=True)
    means = defaultdict(list)
    for s, x in zip(keys, diffs, strict=True):
        means[s].append(x)
    z = np.array([(sum(xs), len(xs)) for xs in means.values()])
    ns = (
        np.random.default_rng(7022).multinomial(
            len(z), np.full(len(z), 1 / len(z)), size=10000
        )
        @ z
    )
    base = float(np.mean([r[1] for r in data]))
    out["out_of_fold"] = {
        "menus": len(data),
        "distinct_starts": len(z),
        "null_mse": base,
        "model_mse": base + float(np.mean(diffs)),
        "paired_difference95": np.quantile(
            ns[:, 0] / ns[:, 1], [0.025, 0.975]
        ).tolist(),
    }
    print(json.dumps(out, indent=2), flush=True)
    (OUT / "reliability.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    report()
