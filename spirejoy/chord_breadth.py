"""Feasibility only. Compare two menu schedules before simulating any new forks.

A bijection on the opaque option keys cannot change the selected screens. All
actions, including skip, would receive the same number of continuations.
"""

from collections import Counter
from itertools import chain

from axis_rollout import OPENINGS
from junction_collect import PER_CELL
from junction_data import load
from relay_cache import paths
from v9_collect import ROLES, read


def choose(options, per_cell, known=()):
    seen = set(known)
    used = set()
    order = []
    for _ in range(per_cell):
        for act in (1, 2, 3):
            pool = [k for k in options if k[0] == act and k[1] not in used]
            if not pool:
                raise ValueError("insufficient distinct openings")
            key = min(pool, key=lambda k: (-len(options[k] - seen), k))
            used.add(key[1])
            order.append(key)
            seen.update(options[key])
    return order


def candidates(role):
    out = {}
    for s in OPENINGS:
        (game,) = read(paths("binary", role, s)[0][0])
        for act, _, actions, _, idx in game["picks"]:
            if len(actions) == 4:
                out[act, f"{role}-{s}", idx] = frozenset(map(tuple, actions))
    return out


def compare(role, menus):
    options = candidates(role)
    old = [
        (r["act"], r["key"], r["idx"]) for r in menus if r["key"].startswith(role + "-")
    ]
    if len(old) != 3 * PER_CELL or not all(k in options for k in old):
        raise ValueError("wrong original schedule")

    def inventory(sequence):
        return set(chain.from_iterable(options[k] for k in sequence))

    remaining = {k: v for k, v in options.items() if k[1] not in {o[1] for o in old}}
    after = choose(remaining, PER_CELL, inventory(old))

    def stats(group):
        counts = Counter(x for k in group for x in options[k] if x[0] == 17)
        return {
            "menus": len(group),
            "actions": 4 * len(group),
            "distinct": len(counts),
            "at_least_twice": sum(n >= 2 for n in counts.values()),
        }

    return {
        "available": stats(options),
        "ordinal": stats(old),
        "same_budget": stats(choose(options, PER_CELL)),
        "combined": stats(old + after),
    }


def measure():
    menus = load()
    return {k: compare(k, menus) for k in ROLES}


if __name__ == "__main__":
    print(measure())
