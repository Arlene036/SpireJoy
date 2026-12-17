"""Out-of-stream check of action selection at all four-stream sparse menus.

Each menu counts once. Inference resamples whole openings, including both
heroes and all of their actions, rather than treating the branches as IID.
Only streams 0 and 1 may choose an action. No selection rule enters fitting.
"""

import argparse
import json
from collections import Counter, defaultdict

import numpy as np

from loom_cache import SHARDS
from prism_cache import files
from prism_forks import MAX_PROB
from relay_cache import ROOT
from span_audit import remaining
from span_data import ROOT as PRIOR
from span_replicate import evaluate


def nominations(grid, logits):
    z = np.asarray(logits, float)
    x = np.asarray(grid, float)
    if (
        z.ndim != 1
        or len(z) < 2
        or x.shape != (4, len(z), 3)
        or not np.isfinite(z).all()
        or not ((x >= 0) & (x <= 1)).all()
        or not np.isin(x[:, :, [0, 2]], (0, 1)).all()
        or not (x[:, :, 1:] <= x[:, :, :1]).all()
    ):
        raise ValueError("bad menu or endpoints")
    greedy = int(z.argmax())
    p = np.exp(z - z.max())
    p /= p.sum()
    r = x[:2, :, 1]
    good = (r > r[:, greedy, None]).all(axis=0)
    result = {}
    for label, score in (
        ("one", r[0]),
        ("two", r.mean(axis=0)),
        ("strict", np.where(good, r.mean(axis=0), -1) if good.any() else z),
        ("win", x[:2, :, 0].mean(axis=0)),
    ):
        # Prefer the behaviour policy in ties, including the all-loss case.
        choices = np.flatnonzero(score == score.max())
        pick = int(choices[z[choices].argmax()])
        change = x[:, pick] - x[:, greedy]
        held = change[2:].mean(axis=0)
        result[label] = Counter(
            menus=1,
            changed=int(pick != greedy),
            changed_sparse=int(pick != greedy and p[pick] < MAX_PROB),
            higher=int(held[1] > 0),
            lower=int(held[1] < 0),
            tied_switch=int(pick != greedy and held[1] == 0),
        )
        for k, v in enumerate(("win", "rule", "high")):
            result[label]["initial_" + v] = float(
                change[: 1 if label == "one" else 2, k].mean()
            )
            result[label]["held_" + v] = float(held[k])
    return result


def aggregate(rows):
    rng = np.random.default_rng(4176)
    keys = [a + "_" + b for a in ("initial", "held") for b in ("win", "rule", "high")]
    groups = defaultdict(Counter)
    total = Counter()
    for seed, c in rows:
        total.update(c)
        groups[seed].update(c)
    x = np.asarray([[c["menus"], *(c[k] for k in keys)] for c in groups.values()])
    s = x[rng.integers(0, len(x), (5000, len(x)))].sum(1)
    ci = np.quantile(s[:, 1:] / s[:, :1], [0.025, 0.975], axis=0)
    return {
        "openings": len(groups),
        "counts": {k: v for k, v in total.items() if k not in keys},
        "deltas": {
            k: [total[k] / total["menus"], *ci[:, i].tolist()]
            for i, k in enumerate(keys)
        },
    }


def check(split):
    rows = defaultdict(list)

    def observe(key, i, rule, games, grid):
        role, s = key.split("-")
        n = grid.shape[1]
        with np.load(files(role, int(s))[0], allow_pickle=False) as f:
            (at,) = np.flatnonzero(f["idx"] == i)
            lo, hi = f["offsets"][at : at + 2]
            z = f["logit"][lo:hi]
        high = np.array(
            [rule.base.target(g) >= rule.base.reference["cut"] for g in games]
        )
        for label, c in nominations(
            np.concatenate((grid, high.reshape(4, n, 1)), axis=2), z
        ).items():
            rows[label].append((s, c))

    base = evaluate(SHARDS if split == "fit" else remaining(), observe=observe)
    if base != json.loads((PRIOR / f"confirm-{split}.json").read_text()):
        raise ValueError("changed streams")
    return {
        "replication": base,
        "selection": {k: aggregate(v) for k, v in rows.items()},
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("split", choices=("fit", "other"))
    a = cli.parse_args()
    d = check(a.split)
    (ROOT / f"recheck-{a.split}.json").write_text(
        json.dumps(d, indent=2, allow_nan=False) + "\n"
    )
    for k, v in d["selection"].items():
        print(k, v["counts"], v["deltas"]["held_rule"])
