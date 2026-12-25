"""Measure PPO signal on all sampled combat menus without choosing any named card."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import OUT, collect

SEEDS = range(120020000, 120020256)


def inspect(row):
    opts = row["tactics"]
    z = row["logits"].astype(float)
    p = np.exp(z - z.max())
    p /= p.sum()
    actions = np.array([o["clear"] for o in opts], dtype=int)
    joy = np.array([o["joy"] for o in opts])
    q = 0.45 * actions + 0.2 * joy
    top = int(z.argmax())
    winners = np.isclose(q, q.max(), rtol=0, atol=1e-8)
    clear = actions > actions[top]
    gap = float(q.max() - q[top])
    # Pre-clipping derivative with respect to the logits at the sampling policy.
    slope = p * (q - p @ q)
    r = Counter(
        menus=1,
        actions=len(opts),
        hard=int(opts[0]["hard"]),
        different=int(gap > 1e-8),
        flat=int(np.ptp(q) < 1e-8),
        rare=int(p.max() >= 0.995),
        better_clear=int(clear.any()),
        rare_clear=int(clear.any() and p[clear].sum() < 0.01),
    )
    if gap < 1e-8:
        return r, None
    mass = float(p[winners].sum())
    r.update(
        rare_best=int(mass < 0.01),
        equal_clear=int(not clear.any()),
        small_gap=int(gap <= 0.005),
    )
    return r, (mass, gap, float(slope[winners].sum()))


def sample(task):
    root, h, s = task
    _, rows = collect(
        OUT / "settled" / "step64", h, s, STREAM, root / f"{h}-{s}", arm="settled"
    )
    return [inspect(r) for r in rows if "tactics" in r]


def main():
    result = {
        "policy": identity(OUT / "settled" / "step64"),
        "start": SEEDS.start,
        "count": len(SEEDS),
    }
    with TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as pool:
        for h in HEROES:
            totals = Counter()
            diffs = []
            for records in pool.map(sample, [(Path(tmp), h, s) for s in SEEDS]):
                for r, d in records:
                    totals.update(r)
                    if d:
                        diffs.append(d)
            result[h] = dict(
                totals, medians=[median(values) for values in zip(*diffs, strict=True)]
            )
            print(h, result[h])
    Path("results/graph30-signal.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main()
