"""What differs when the updated towers play from the same forced choice?

Pair every option using policy streams 2 and 3 and the exact same observed
parent. Count outcomes by menu, then resample whole opening indices. There
are no new autonomous starts here. Both towers may change after the fork.
"""

import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np

from loom_cache import SHARDS
from loom_data import paired_weights
from loom_reward import Loom
from prism_collect import TRAIN, actors
from prism_forks import schedule
from span_confirm import BINARY
from span_data import ROOT
from span_fit import validate
from v9_collect import ROLES, digest, read


def compare(x):
    """Axes are policy, stream, option and outcome (W, R, H)."""
    grid = np.asarray(x, float)
    if (
        grid.ndim != 4
        or grid.shape[:2] != (2, 2)
        or grid.shape[-1] != 3
        or not ((grid >= 0) & (grid <= 1)).all()
    ):
        raise ValueError("not a paired panel")
    w, r, h = grid.transpose(3, 0, 1, 2)
    if (
        not np.isin(w, [0, 1]).all()
        or not np.isin(h, [0, 1]).all()
        or (r > w).any()
        or (h > w).any()
        or (w != (r > 0)).any()
    ):
        raise ValueError("unexpected terminal outcome")
    past, now = [paired_weights(g[:, :, :2])[1] for g in grid]
    counts = Counter(
        menus=1,
        options=grid.shape[2],
        paths=w[0].size,
        base_wins=int(w[0].sum()),
        new_wins=int(w[1].sum()),
        base_high=int(h[0].sum()),
        new_high=int(h[1].sum()),
        lost=int((w[0] > w[1]).sum()),
        gained=int((w[0] < w[1]).sum()),
        both_won=int((w[0] * w[1]).sum()),
        high_gained=int((h[0] < h[1]).sum()),
        high_lost=int((h[0] > h[1]).sum()),
        prior_pairs=int(np.count_nonzero(past)),
        new_pairs=int(np.count_nonzero(now)),
        kept=int((past * now > 0).sum()),
        reversed=int((past * now < 0).sum()),
        unresolved=int(((past != 0) & (now == 0)).sum()),
        emerged=int(((past == 0) & (now != 0)).sum()),
    )
    return counts, (grid[1] - grid[0]).mean(axis=(0, 1))


def join(rule, a, b, i):
    if a[0] != b[0]:
        raise ValueError("unequal parents")
    ((act, _, opts, _, _),) = [q for q in a[0]["picks"] if q[-1] == i]
    n = len(opts)
    for batch in (a, b):
        if [g["fork"] for g in batch[1:]] != [
            [i, act, t, j, n] for t in (2, 3) for j in range(n)
        ]:
            raise ValueError("wrong interventions")
    rows = []
    for g in a[1:] + b[1:]:
        w, r = rule.terms(g)[:2]
        h = rule.base.target(g) >= rule.base.reference["cut"]
        rows.append((w, r, float(h)))
    return compare(np.asarray(rows).reshape(2, 2, n, 3))


def measure(shards=SHARDS):
    prior = list(map(digest, actors()))
    after = validate("span")["actors"]
    binary = digest(BINARY)
    counts = {k: Counter() for k in ROLES}
    grouped = defaultdict(list)
    fingerprint = sha256()
    for a, b in shards:
        dest = [ROOT / k / f"{a}-{b - 1}" for k in ("confirm", "refork")]
        targets = schedule(range(a, b))
        for folder, suffix in zip(dest, ([], after), strict=True):
            summary = json.loads((folder / "summary.json").read_text())
            if (
                summary["program"] != binary
                or summary.get("continuation_actors", []) != suffix
                or json.loads((folder / "roots.json").read_text()) != targets
                or json.loads((folder / "config.json").read_text())
                != ["sweep", binary, *prior, *suffix, list(TRAIN[a:b])]
            ):
                raise ValueError("changed prefix, observer or suffix")
        for key, i in targets.items():
            role, s = key.split("-")
            paths = [p / (key + ".gz") for p in dest]
            for p in paths:
                fingerprint.update(bytes.fromhex(digest(p)))
            stats, change = join(Loom(role), *map(read, paths), i)
            counts[role].update(stats)
            grouped[s].append(change)
    all_counts = sum(counts.values(), Counter())
    x = np.array([[len(v), *np.sum(v, axis=0)] for v in grouped.values()])
    rng = np.random.default_rng(6107)
    samples = x[rng.integers(0, len(x), (5000, len(x)))].sum(axis=1)
    deltas = {
        k: {
            "mean": float(x[:, j].sum() / x[:, 0].sum()),
            "interval": np.quantile(
                samples[:, j] / samples[:, 0], [0.025, 0.975]
            ).tolist(),
        }
        for j, k in enumerate(("win", "rule", "high"), 1)
    }
    return {
        "counts": dict(all_counts),
        "roles": counts,
        "groups": len(x),
        "inputs": fingerprint.hexdigest(),
        "prefix": prior,
        "suffix": after,
        "simulator": binary,
        "deltas": deltas,
    }


if __name__ == "__main__":
    d = measure()
    if (
        d["counts"]["menus"] != 29
        or d["counts"]["options"] != 116
        or d["counts"]["paths"] != 232
    ):
        raise ValueError("unexpected paired experiment size")
    (ROOT / "shift.json").write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(d["counts"], d["deltas"])
