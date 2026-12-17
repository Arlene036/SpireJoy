"""Descriptive stability of terminal preference signs on archived paired streams."""

from collections import Counter
from itertools import combinations

import numpy as np

from duet_holdout import observations
from duet_reward import Duet
from replica_probe import BLOCKS, group
from v9_collect import ROLES, read


def cross_check(diff):
    """On four informative streams, predict each sign from one or three others."""
    c = Counter()
    if len(diff) == 4:
        c["four"] += 1
        for i, value in enumerate(diff):
            other = np.delete(diff, i)
            agree = int((other * value > 0).sum())
            c["one_of_three"] += agree
            c["majority"] += int(agree >= 2)
            c["average"] += int(value * other.sum() > 0)
            if agree in (0, 3):
                c["unanimous"] += 1
                c["confirmed"] += int(agree == 3)
    return c


def repeats(y):
    if y.ndim != 3 or y.shape[0] != 4 or y.shape[2] != 4 or not np.isfinite(y).all():
        raise ValueError("expected four complete matched streams")
    w = y[:, :, 0]
    if not np.isin(w, (0, 1)).all() or np.any(y < 0) or np.any(y > w[:, :, None]):
        raise ValueError("inconsistent outcome")
    c = Counter(menus=1)
    for a, b in combinations(range(y.shape[1]), 2):
        c["pairs"] += 1
        together = (w[:, a] * w[:, b]).astype(bool)
        # The quality difference in training is masked outside joint wins.
        for name, values in (
            ("win", w[:, a] - w[:, b]),
            ("joint", np.where(together, y[:, a, 2] - y[:, b, 2], 0.0)),
            ("terminal", y[:, a, 2] - y[:, b, 2]),
        ):
            diff = values[values != 0]
            if name == "joint":
                c.update(cross_check(diff))
            c[name + "_signals"] += len(diff)
            if len(diff) >= 2:
                c[name + "_pairs"] += 1
                c[name + "_reversed"] += int(diff.min() < 0 < diff.max())
                for x, z in combinations(diff, 2):
                    c[name + "_comparisons"] += 1
                    c[name + "_agree"] += int(x * z > 0)
    return c


def audit():
    stats = {k: Counter() for k in ROLES}
    for i, starts in enumerate(BLOCKS):
        path, _ = group(i)
        for k in ROLES:
            for s in starts:
                _, *branches = read(path / f"{k}-{s}.gz")
                stats[k].update(parts(branches, Duet(k)))
                acts = {g["fork"][0]: g["fork"][1] for g in branches}
                for root, y in observations(Duet(k), branches).items():
                    count = repeats(y)
                    stats[k].update(count)
                    stats[k].update(
                        {
                            f"act{acts[root]}_{key}": count[key]
                            for key in ("menus", "joint_comparisons", "joint_agree")
                        }
                    )
    return stats


def parts(branches, rule):
    """Evaluate the same four components on each pairing of winning continuations."""
    from cascade_reward import observe as cascade
    from duet_reward import evidence
    from reprise_reward import observe as recurrence
    from switch_reward import normalize

    grids = {}
    for game in branches:
        i, _, s, a, n = game["fork"]
        y = grids.setdefault(i, np.full((4, n, 5), np.nan))
        if np.isfinite(y[s, a, 0]):
            raise ValueError("duplicate action")
        if game["won"]:
            y[s, a] = [
                1,
                rule.base.target(game),
                normalize(cascade(game)[0], rule.parent.q),
                normalize(recurrence(game)[0], rule.q),
                evidence(game)[0],
            ]
        else:
            y[s, a] = 0
    stats = Counter()
    for y in grids.values():
        if not np.isfinite(y).all():
            raise ValueError("missing component")
        for a, b in combinations(range(y.shape[1]), 2):
            joint = (y[:, a, 0] * y[:, b, 0]).astype(bool)
            diffs = y[joint, a, 1:] - y[joint, b, 1:]
            for x, z in combinations(diffs, 2):
                for k, v, t in zip("SCIE", x, z, strict=True):
                    stats[k + "_total"] += 1
                    if v and t:
                        stats[k + "_available"] += 1
                        stats[k + "_agree"] += int(v * t > 0)
    return stats
