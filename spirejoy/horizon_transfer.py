"""Leave one policy stream out, using only training openings. No gradients or ID inputs."""

import json
from collections import Counter

import numpy as np

from duet_reward import Duet
from horizon_collect import ROOT, tasks
from horizon_reward import bonus, engine, repeated, split
from v9_collect import ROLES

NAMES = ("win", "finale", "bonus", "half", "early")


def preference(table):
    """Each column chooses with three streams, then scores the omitted stream.

    Tied top sets get a uniform mixture. The comparator is uniform over the
    same legal options. All measurements share roots and are descriptive.
    """
    if (
        table.ndim != 3
        or table.shape[0] != 4
        or table.shape[2] != 4
        or not np.isfinite(table).all()
    ):
        raise ValueError("incomplete action grid")
    w, j, h, q = table.transpose(2, 0, 1)
    if not np.isin(w, [0, 1]).all() or not np.all(
        (0 <= j) & (j <= q) & (q <= w) & (0 <= h) & (h <= w)
    ):
        raise ValueError("invalid returns")
    values = np.stack(
        [
            w,
            0.2 * w + 0.8 * j,
            0.2 * w + 0.8 * q,
            0.2 * w + 0.4 * (j + h),
            0.2 * w + 0.8 * h,
        ],
        axis=2,
    )
    out = {tag: Counter() for tag in NAMES}
    for i in range(4):
        train = np.delete(values, i, axis=0).mean(0)
        weights = (train >= train.max(0) - 1e-12).astype(float)
        weights /= weights.sum(0)
        for n, tag in enumerate(NAMES):
            change = (weights[:, n] - 1 / len(train)) @ table[i]
            out[tag].update(
                tests=1,
                moved=int(not np.allclose(weights[:, n], weights[:, 1])),
                unique=int(np.sum(weights[:, n] > 0) == 1),
                win=float(change[0]),
                finale=float(change[1]),
                repeat=float(change[2]),
                bonus=float(change[3]),
            )
    return out


def audit():
    out = {k: {tag: Counter() for tag in NAMES} for k in ROLES}
    for k, _, games in tasks():
        scorer = Duet(k)
        tables = {}
        for g in games[1:]:
            root, _, s, a, n = g["fork"]
            y = tables.setdefault(root, np.full((4, n, 4), np.nan))
            if np.isfinite(y[s, a]).any():
                raise ValueError("duplicate continuation")
            if g["won"]:
                j = scorer.target(g)
                xs = [engine(b) for b in split(g)[0]]
                y[s, a] = 1, j, repeated(xs), bonus(True, j, xs)
            else:
                y[s, a] = 0
        for table in tables.values():
            if table.shape[1] == 1:
                continue
            for tag, c in preference(table).items():
                out[k][tag].update(c)
    return out


if __name__ == "__main__":
    (ROOT / "transfer.json").write_text(
        json.dumps(audit(), indent=2, allow_nan=False) + "\n"
    )
