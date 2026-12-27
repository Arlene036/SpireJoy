"""Fixed fresh starts, plus simulator-only restart states during joint training."""

from random import Random

from g26_eval import HEROES
from g65_policy import FRESH, PRE, REGIMES, STEPS


def schedule(pools):
    rng = Random(65000)
    keys = {}
    for key in sorted(pools):
        values = sorted(pools[key])
        rng.shuffle(values)
        keys[key] = values

    def choose(h, k, n):
        a = keys[h, k]
        s = a[n % len(a)]
        pool = pools[h, k][s]
        return s, pool[(n // len(a)) % len(pool)]

    plan = []
    for i in range(STEPS):
        batch = []
        for h in HEROES:
            for j, k in enumerate(
                (
                    ("near", "prior")[i % 2],
                    ("inside", "entry")[i % 2],
                    ("late", "second")[i % 2],
                    "fight",
                    "new",
                    "new",
                    "new",
                    "new",
                )
            ):
                s, cut = (
                    choose(h, k, i if j == 3 else i // 2)
                    if j < 4 and i >= PRE
                    else (FRESH + 8 * i + j, [])
                )
                k = k if cut else "new"
                fork = "1,2" if j in (1, 3, 5) else "10"
                batch.append((h, s, k, cut, fork))
        plan.append(batch)
    return plan


def tasks(arm, folder, plan, i):
    if arm not in REGIMES or not 0 <= i < STEPS:
        raise ValueError(arm)
    return [
        (
            folder,
            h,
            s,
            65000 + 32 * i + 2 * j + u,
            cut,
            fork if not u else None,
            k,
            *REGIMES[arm],
        )
        for j, (h, s, k, cut, fork) in enumerate(plan[i])
        for u in (0, 1)
    ]
