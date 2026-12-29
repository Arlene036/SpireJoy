"""Fresh paired starts and preassigned sweep families."""

import json

from g26_eval import HEROES
from g76_schedule import PLAN
from g79_play import KEYS, PRE, STEPS

PAIRS = (
    (("map", "9"),) * 2
    + (("combat", "1,2"),) * 2
    + (("rest", "15"),)
    + (("draft", "10"),) * 3
)


def curriculum(name):
    if name not in KEYS:
        raise ValueError(name)
    plan = json.loads(PLAN.read_text())[:PRE]
    for i in range(STEPS - PRE):
        plan.append(
            [
                [h, 198100000 + 16 * i + 8 * j + u, k, [], sweep]
                for j, h in enumerate(HEROES)
                for u, (k, sweep) in enumerate(PAIRS)
            ]
        )
    return plan


def tasks(arm, folder, plan, i):
    if not PRE <= i < STEPS:
        raise ValueError(i)
    return [
        (
            folder,
            h,
            s,
            8400000 + 32 * i + 2 * j + u,
            cut,
            fork if u == 0 else None,
            k,
            "block",
            "unit",
        )
        for j, (h, s, k, cut, fork) in enumerate(plan[i])
        for u in (0, 1)
    ]
