"""Post-fit diagnostic. How often do alternative winning routes replicate?

One random stream nominates a deviation from the frozen behavior greedy action.
The other stream tests that nomination. Swap the streams and average the two
estimates within a menu. Neither the nominees nor their scores enter fitting.
"""

import json
from collections import Counter
from hashlib import sha256

import numpy as np

from loom_cache import SHARDS
from loom_reward import Loom
from prism_cache import files
from prism_collect import ROOT as SOURCE
from prism_forks import MAX_PROB, schedule
from span_audit import remaining
from span_data import ROOT
from v9_collect import digest, read


def compare(grid, logits):
    """Grid axes are independent policy streams, legal actions and (W, R, H)."""
    z = np.asarray(logits, float)
    if z.ndim != 1 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError("not a menu")
    grid = np.asarray(grid, float)
    if grid.shape != (2, len(z), 3) or not ((grid >= 0) & (grid <= 1)).all():
        raise ValueError("unexpected endpoints")
    w, r, h = grid.transpose(2, 0, 1)
    if not (
        np.isin(w, [0, 1]).all()
        and np.isin(h, [0, 1]).all()
        and (h <= w).all()
        and (r <= w).all()
        and ((r > 0) == (w == 1)).all()
    ):
        raise ValueError("inconsistent win gating")
    p = np.exp(z - z.max())
    p /= p.sum()
    low = p < MAX_PROB
    if not low.any():
        raise ValueError("not a sparse menu")
    prior = int(z.argmax())
    repeat = w.min(axis=0) > 0
    alternatives = r > r[:, prior, None]
    replicated = alternatives.all(axis=0)
    out = Counter(
        menus=1,
        options=len(p),
        sparse=int(low.sum()),
        prior_both=int(repeat[prior]),
        two_winners=int(repeat.sum() >= 2),
        all_winners=int(repeat.all()),
        sparse_both=int((repeat & low).sum()),
        consistent=int(replicated.any()),
        consistent_sparse=int((replicated & low).any()),
        better_same_wins=int(repeat[prior] and replicated.any()),
        sparse_same_wins=int(repeat[prior] and (replicated & low).any()),
    )
    for a, b in ((0, 1), (1, 0)):
        # Stay at the reference on ties. Resolve remaining ties using prior logits.
        select = np.flatnonzero(r[a] == r[a].max())
        nominee = int(select[np.argmax(z[select])])
        if nominee == prior:
            continue
        out.update(
            switched=1,
            switched_low=int(low[nominee]),
            held_better=int(alternatives[b, nominee]),
            held_worse=int(r[b, nominee] < r[b, prior]),
        )
        for k, c in enumerate(("win", "rule", "high")):
            out["selected_" + c] += float(grid[a, nominee, k] - grid[a, prior, k]) / 2
            out["held_" + c] += float(grid[b, nominee, k] - grid[b, prior, k]) / 2
    return out


def evaluate(shards):
    fingerprint = sha256()
    rows = []
    for a, b in shards:
        folder = SOURCE / "continuations" / f"{a}-{b - 1}"
        for key, i in schedule(range(a, b)).items():
            role, seed = key.split("-")
            path = folder / (key + ".gz")
            fingerprint.update(bytes.fromhex(digest(path)))
            parent, *children = read(path)
            ((act, _, opts, _, _),) = [q for q in parent["picks"] if q[-1] == i]
            n = len(opts)
            if [g["fork"] for g in children] != [
                [i, act, t, j, n] for t in (0, 1) for j in range(n)
            ]:
                raise ValueError("coverage or order")
            with np.load(files(role, int(seed))[0], allow_pickle=False) as x:
                (at,) = np.flatnonzero(x["idx"] == i)
                m, k = x["offsets"][at : at + 2]
                z = x["logit"][m:k]
                if len(z) != n:
                    raise ValueError("action alignment")
            rule = Loom(role)
            outcomes = []
            for g in children:
                w, r = rule.terms(g)[:2]
                high = rule.base.target(g) >= rule.base.reference["cut"]
                outcomes.append((w, r, float(high)))
            counts = compare(np.asarray(outcomes).reshape(2, n, 3), z)
            rows.append((seed, counts))
    totals = Counter()
    groups = {}
    for seed, counts in rows:
        totals.update(counts)
        groups.setdefault(seed, Counter()).update(counts)
    # Keep both characters, all alternatives and both stream directions together.
    metrics = [
        s + "_" + k for s in ("selected", "held") for k in ("win", "rule", "high")
    ]
    a = np.asarray([[v["menus"]] + [v[k] for k in metrics] for v in groups.values()])
    rng = np.random.default_rng(3960)
    pooled = a[rng.integers(0, len(a), (5000, len(a)))].sum(axis=1)
    delta = pooled[:, 1:] / pooled[:, 0:1]
    summary = {
        k: {
            "mean": totals[k] / totals["menus"],
            "interval": np.quantile(delta[:, i], [0.025, 0.975]).tolist(),
        }
        for i, k in enumerate(metrics)
    }
    return {
        "inputs": fingerprint.hexdigest(),
        "groups": len(groups),
        "counts": {k: v for k, v in totals.items() if k not in metrics},
        "deltas": summary,
    }


if __name__ == "__main__":
    d = {"fit": evaluate(SHARDS), "new_endings": evaluate(remaining())}
    (ROOT / "switch.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
