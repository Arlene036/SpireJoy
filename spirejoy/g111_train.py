"""A matched terminal credit test at the end of the scratch curriculum."""

import sys
from pathlib import Path
from unittest.mock import patch

import g89_collect
import g110_train as base
from g26_eval import HEROES
from g110_plan import ranges
from g111_bank import BASE, DIR, TEST, load, rank
from joyrm import earned111
from v8_collect import digest

ORIGINAL = base.schedule
BACKBONE = base.sources


def menus(r, phase):
    fight = phase == "lead2"
    actions = r["best"]["actions"]
    return [
        i
        for lo, hi, act, room in ranges(r)
        if act == 3 and bool(room) == fight
        for i in range(lo, hi)
        if actions[i][0] in ((1, 2) if fight else (10,)) and actions[i][2] > 1
    ]


def curriculum(rows, h, phase):
    available = sorted(
        [r for r in rows if r["hero"] == h and menus(r, phase)],
        key=lambda r: rank(r["best"]),
        reverse=True,
    )
    wins = [x for x in available if x["best"]["won"]]
    near = [x for x in available if not x["best"]["won"]]
    if not available:
        raise ValueError("no legal starting position")
    # Two in three slots prioritize a witnessed victory when available.
    positions = []
    used = set()
    counters = [0, 0]
    for j in range(24):
        group = int(j % 3 == 2)
        source = (near if group else wins) or available
        row = source[counters[group] % len(source)]
        counters[group] += 1
        points = menus(row, phase)
        s = row["opening"]
        at = min(
            points,
            key=lambda p: (
                (s, p) in used,
                abs(p - points[round((1 - j / 23) * (len(points) - 1))]),
            ),
        )
        used.add((s, at))
        positions.append((s, row["best"]["actions"][:at]))
    return positions


def schedule(k):
    plan = ORIGINAL("control")
    if k in ("local", "full"):
        rows = load()
        for h in HEROES:
            for phase in ("late", "lead2"):
                pairs = curriculum(rows, h, phase)
                for b, (s, prefix) in zip(plan[104:], pairs, strict=True):
                    (x,) = [a for a in b if a[0] == h and a[2] == phase]
                    x[1], x[3] = s, prefix
    elif k != "control":
        raise ValueError(k)
    if set(TEST).intersection(x[1] for b in plan for x in b) or any(
        len({(x[0], x[1], len(x[3])) for x in b}) != 16 for b in plan[104:]
    ):
        raise ValueError("overlap")
    return plan


def sources(k):
    prior = BACKBONE("control")
    if k == "control":
        return prior
    dependencies = [
        DIR / "index.json",
        "g111_bank.py",
        "g111_train.py",
        "g110_plan.py",
        "GRAPH111_PLAN.md",
        "joyrm/earned111.py",
    ]
    return prior | {str(f): digest(Path(f)) for f in dependencies}


def run(k, n):
    if k not in ("full", "local"):
        raise ValueError("control is reused unchanged")
    rule = earned111.evaluate if k == "full" else g89_collect.evaluate
    with (
        patch.multiple(base, BASE=BASE, sources=sources, schedule=schedule),
        patch.object(g89_collect, "evaluate", rule),
    ):
        base.run(k, n)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
