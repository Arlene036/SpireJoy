"""On each trained actor's own menus, how much room is there to alter a card choice?"""

from collections import Counter
from pathlib import Path

import numpy as np

from g14_run import OUT, ROLES, TEST, check, config, read, write


def inspect(g, k):
    stats = Counter()
    for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
        if len(raw) < 2:
            continue
        active = np.array([a[0] == 17 and any(v) for a, v in zip(p[2], x, strict=True)])
        old = int(np.argmax(raw))
        stats.update(menus=1, exposed=int(active.any()), two=int(active.sum() >= 2))
        if active.sum() < 2 or not active[old]:
            if old != p[3]:
                raise ValueError("choice changed outside eligible group")
            continue
        stats["eligible"] += 1
        if np.sum(active & (np.asarray(raw) == raw[old])) > 1:
            stats["top_ties"] += 1
        # The projection adds a common constant across supported cards. It
        # cancels from pairwise margins. Keep the same top score at each dose.
        raw = np.asarray(raw, dtype=float)
        delta = (np.asarray(z) - raw) / k
        stats["any_positive_slope"] += int(delta[active].max() > delta[old] + 1e-5)
        for factor in (1, 2, 4, 8, 16):
            new = raw.copy()
            new[active] += factor * delta[active]
            new[active] = raw[old] + (new[active] - new[active].max())
            selected = int(new.argmax())
            stats[f"changes_{factor}"] += int(selected != old)
            if k == factor and selected != p[3]:
                raise ValueError("failed to reconstruct nominal dose")
    return stats


def main():
    result = {}
    for arm in ("split", "strong"):
        r = config(arm)
        result[arm] = {}
        for h in ROLES:
            c = Counter()
            for s in TEST:
                (g,) = read(OUT / arm / f"{h}-{s}.gz")
                check(g, r)
                c.update(inspect(g, r["conditional"]))
            result[arm][h] = c
    write(Path("results/graph14-scope.json"), result)


if __name__ == "__main__":
    main()
