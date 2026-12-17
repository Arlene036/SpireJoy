"""Use every autonomous reward row with the original per-parent screen mass."""

from collections import Counter

import numpy as np


def dense_rows(rows, states, episodes, targets, advantages, mass):
    # Before the two-stage sampler, each eligible menu and then each branch is
    # equiprobable. Conditional on the branch every Build row has equal mass.
    branches = []
    for start, end, _, _, root in episodes[1:]:
        build = int(np.count_nonzero(states["tower"][start:end] == 0))
        if build:
            branches.append((start, end, root, build))
    counts = Counter(root for _, _, root, _ in branches)
    candidates = []
    for start, end, root, build in branches:
        for i in range(start, end):
            if i not in rows or rows[i]["dtype"] != 10:
                continue
            row = rows[i]
            if row["is_combat"] or states["tower"][i] != 0:
                raise ValueError("reward marked as Combat")
            weight = 1.0 / (counts[root] * build)
            candidates.append(
                dict(
                    row,
                    target=targets[i],
                    adv=advantages[i],
                    suffix=True,
                    h=states["h"][i].copy(),
                    weight=weight,
                )
            )
    total = sum(r["weight"] for r in candidates)
    if bool(mass) != bool(total):
        raise ValueError("cannot preserve a zero screen mass")
    for r in candidates:
        r["weight"] *= mass / total
    return candidates


def expand(batch, extra):
    """Replace sampled reward rows only, keeping those used for normalization fixed."""
    rest = [r for r in batch if not (r["suffix"] and r["dtype"] == 10)]
    if not all(
        r["suffix"] and r["dtype"] == 10 and not r["is_combat"] and r["weight"] > 0
        for r in extra
    ):
        raise ValueError("invalid reward row")
    if not np.isclose(
        len(batch) - len(rest), sum(r["weight"] for r in extra), rtol=0, atol=1e-7
    ):
        raise ValueError("different reward mass")
    return rest + extra
