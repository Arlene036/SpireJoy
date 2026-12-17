"""Compare direction stability only on the same four winning continuations."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from statistics import fmean

import numpy as np

from duet_reward import Duet
from horizon_collect import ROOT, tasks
from horizon_reward import bonus, engine, repeated, split
from v9_collect import ROLES


def compare(grid):
    """One observation uses two actions in two streams. Scores can tie or be absent."""
    if grid.ndim != 3 or grid.shape[0] != 4 or grid.shape[2] != 5:
        raise ValueError("need four complete streams")
    counts = Counter(menus=1)
    for a, b in combinations(range(grid.shape[1]), 2):
        counts["pairs"] += 1
        for i, j in combinations(range(4), 2):
            rows = grid[[i, j]][:, [a, b]]
            if not np.isfinite(rows).all():
                continue
            counts["eligible"] += 1
            signs = np.sign(rows[:, 0] - rows[:, 1])
            for col, key in enumerate(("first", "last", "duet", "horizon", "repeat")):
                product = signs[:, col].prod()
                counts[key + "_informative"] += int(product != 0)
                counts[key + "_agree"] += int(product > 0)
            if np.all(signs[:, :2]):
                counts["matched"] += 1
                for col, key in enumerate(("first", "last")):
                    counts[key + "_matched"] += int(signs[0, col] == signs[1, col])
    return counts


def parent(role, games):
    final = Duet(role)
    payoffs = {}
    grids = {}
    seen = set()
    acts = {}
    stats = Counter(parents=1)
    extras = []
    for g in games[1:]:
        root, act, s, a, n = g["fork"]
        if (root, s, a) in seen or not (0 <= s < 4 and 0 <= a < n):
            raise ValueError("bad assignment")
        seen.add((root, s, a))
        acts[root] = act
        grid = grids.setdefault(root, np.full((4, n, 5), np.nan))
        if grid.shape[1] != n:
            raise ValueError("changed legal set")
        stats["suffixes"] += 1
        table = payoffs.setdefault(root, np.zeros((4, n, 3)))
        if not g["won"]:
            continue
        earlier, bosses = split(g)
        initial = [engine(t) for t in earlier]
        q = final.target(g)
        change = bonus(True, q, initial) - q
        stats.update(
            wins=1,
            prior_fights=len(initial),
            increased=int(change > 0),
            positive_fights=sum(x > 0 for x in initial),
        )
        table[s, a] = 1, q, q + change
        extras.append(change)
        if len(initial) >= 3:
            grid[s, a] = (
                fmean(initial[:3]),
                fmean(map(engine, bosses)),
                q,
                q + change,
                repeated(initial),
            )
            stats["available"] += 1
    if len(seen) != 4 * sum(g.shape[1] for g in grids.values()):
        raise ValueError("missing option")
    for i, g in grids.items():
        c = compare(g)
        stats.update(c)
        stats.update(
            {
                f"act{acts[i]}_{k}": v
                for k, v in c.items()
                if k
                in ("menus", "eligible", "matched", "first_matched", "last_matched")
            }
        )
    stats.update(resolution(payoffs.values()))
    return stats, extras


def audit():
    changes = defaultdict(list)
    result = {r: Counter() for r in ROLES}
    for role, _, games in tasks():
        stats, extra = parent(role, games)
        result[role].update(stats)
        changes[role].extend(extra)
    for k, c in result.items():
        c["mean_change_on_win"] = fmean(changes[k])
        c["mean_change_all"] = sum(changes[k]) / c["suffixes"]
    return result


def resolution(values):
    """Compare argmax sets before/after the new bonus, keeping ties explicit."""
    counts = Counter()
    for v in values:
        if (
            v.ndim != 3
            or v.shape[0] != 4
            or v.shape[2] != 3
            or not np.isfinite(v).all()
        ):
            raise ValueError("missing streams")
        if v.shape[1] < 2:
            counts["single"] += 1
            continue
        w, j, h = v.mean(0).T
        if not (
            np.isin(v[:, :, 0], [0, 1]).all() and np.all((0 <= j) & (j <= h) & (h <= w))
        ):
            raise ValueError("inconsistent menu returns")
        old = 0.2 * w + 0.8 * j
        new = 0.2 * w + 0.8 * h
        a, b = old == old.max(), new == new.max()
        counts.update(
            legal_menus=1,
            all_lost=int(w.max() == 0),
            all_won=int(w.min() == 1),
            win_tied=int((w == w.max()).sum() > 1),
            rules_disagree=int(not (a & b).any()),
            rule_tie_changed=int(not np.array_equal(a, b)),
            no_signal=int(np.ptp(new) == 0),
            tradeoff=int(w[b].max() < w.max()),
        )
        counts["max_change_sum"] += float(np.ptp(new - old))
        counts["gap_sum"] += float(np.ptp(old))
        for left, right in combinations(range(len(w)), 2):
            delta = old[left] - old[right]
            delta_new = new[left] - new[right]
            counts.update(
                all_pairs=1,
                reversed=int(delta * delta_new < 0),
                untied=int(delta == 0 and delta_new != 0),
            )
    return counts


if __name__ == "__main__":
    out = audit()
    (ROOT / "stability.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print(out)
