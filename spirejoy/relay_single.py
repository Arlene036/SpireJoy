"""Exact integration over the legal choice at a single existing fork.

Each option has four logged continuations. No branch is chosen or trained
on here. Average conditional outcomes across actions before averaging menus.
"""

import json
from collections import Counter

import numpy as np

from loom_cache import SHARDS
from prism_cache import files
from prism_forks import MAX_PROB
from relay_recheck import aggregate
from span_audit import remaining
from span_data import ROOT
from span_replicate import evaluate


def effects(grid, logits):
    z = np.asarray(logits, float)
    x = np.asarray(grid, float)
    if (
        z.ndim != 1
        or len(z) < 2
        or x.shape != (4, len(z), 3)
        or not np.isfinite(z).all()
        or not ((0 <= x) & (x <= 1)).all()
        or not (x[:, :, 2] <= x[:, :, 0]).all()
    ):
        raise ValueError("invalid panel")
    p = np.exp(z - z.max())
    p /= p.sum()
    rare = p < MAX_PROB
    if not rare.any():
        raise ValueError("expected an exploration fork")
    u = np.full_like(p, 1 / len(p))
    base = x.mean(axis=0)
    result = Counter(menus=1, options=len(p))
    for k, dist in (("ordinary", p), ("uniform", u)):
        result[k + "_rare"] = float(dist @ rare)
        for i, metric in enumerate(("win", "rule", "high")):
            result[k + "_" + metric] = float(dist @ base[:, i])
            result[k + "_rare_" + metric] = float((dist * rare) @ base[:, i])
    for half, sl in (("initial", x[:2]), ("held", x[2:])):
        for i, metric in enumerate(("win", "rule", "high")):
            result[half + "_" + metric] = float((u - p) @ sl[:, :, i].mean(0))
    return result


def review(shards, split):
    rows = []

    def observe(key, i, rule, games, grid):
        role, seed = key.split("-")
        n = grid.shape[1]
        with np.load(files(role, int(seed))[0], allow_pickle=False) as archive:
            (at,) = np.flatnonzero(archive["idx"] == i)
            lo, hi = archive["offsets"][at : at + 2]
            z = archive["logit"][lo:hi]
        flag = np.array(
            [rule.base.target(g) >= rule.base.reference["cut"] for g in games]
        )
        row = effects(np.concatenate([grid, flag.reshape(4, n, 1)], axis=2), z)
        rows.append((int(seed), row))

    meta = evaluate(shards, observe=observe)
    if meta != json.loads((ROOT / f"confirm-{split}.json").read_text()):
        raise ValueError("unverified sample")
    d = aggregate(rows)
    for k in tuple(d["counts"]):
        if k not in ("menus", "options"):
            d.setdefault("mean_per_menu", {})[k] = d["counts"].pop(k) / len(rows)
    return d


if __name__ == "__main__":
    report = {
        s: review(shards, s) for s, shards in (("fit", SHARDS), ("other", remaining()))
    }
    print(report["other"])
    from pathlib import Path

    Path("results/relay-single.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
