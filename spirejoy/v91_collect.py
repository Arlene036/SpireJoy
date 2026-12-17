"""Card-neutral coverage schedule. Only menu identifiers, not values, guide sampling."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from v9_collect import ROLES, ROOT, collect, read, train_starts, weights

OUT = Path("runs/v91")
SOURCE = ROOT / "r0" / "03" / "V9"
STARTS = range(96510000, 96510008)
MASK = 2**64 - 1


def streams(x):
    """Match the original actor's SplitMix64 reservoir."""
    while True:
        x = (x + 0x9E3779B97F4A7C15) & MASK
        y = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        y = ((y ^ (y >> 27)) * 0x94D049BB133111EB) & MASK
        yield y ^ (y >> 31)


def reservoir(role, s, menus):
    rng = streams(s ^ (0x9ABA60F if role == "Silent" else 0x1EDC344) ^ 0xD573A35)
    seen = Counter()
    chosen = {}
    for act, _, _, _, index in menus:
        seen[act] += 1
        if next(rng) % seen[act] == 0:
            chosen[act] = index
    return chosen


def offered(opts):
    return frozenset(key for kind, key in opts if kind == 17)


def history():
    out = {role: Counter() for role in ROLES}
    for n in range(4):
        folder = ROOT / "r0" / f"{n:02d}" / ("initial" if n == 0 else "V9-data")
        for role in ROLES:
            for s in train_starts(0, n):
                g, *branches = read(folder / f"{role}-{s}.gz")
                actual = {x["fork"][0] for x in branches}
                if set(reservoir(role, s, g["picks"]).values()) != actual:
                    raise ValueError("reservoir did not replay")
                for _, _, opts, _, i in g["picks"]:
                    if i in actual:
                        out[role].update(offered(opts))
    return out


def select(pool, prior):
    # A menu per reached act with the exact same action count as the
    # historical reservoir. Never use policy rank, human data or outcomes.
    chosen = {}
    visits = prior.copy()
    for group, options in pool.items():

        def priority(item, visits=visits):
            hist = sorted(visits[k] for k in item[1])
            return (hist.count(0), sum(1 / (1 + c) for c in hist))

        idx, keys = max(options, key=priority)
        chosen[group] = idx
        visits.update(keys)
    return chosen


def schedule(records, prior, starts=STARTS):
    main = {}
    check = defaultdict(list)
    result = {}
    for role in ROLES:
        pool = {}
        keys = {}
        old = {}
        all_ids = set()
        for s in starts:
            menus = records[role, s]["picks"]
            ref = reservoir(role, s, menus)
            lookup = {i: opts for _, _, opts, _, i in menus}
            for i, opts in lookup.items():
                keys[s, i] = offered(opts)
                all_ids.update(keys[s, i])
            for act, index in ref.items():
                old[s, act] = index
                pool[s, act] = [
                    (i, keys[s, i])
                    for a, _, opts, _, i in menus
                    if a == act and len(opts) == len(lookup[index])
                ]
        # Precommitted shuffle for order and ties. Never sort by entity ID.
        rng = random.Random(9153)
        groups = list(pool)
        rng.shuffle(groups)
        for items in pool.values():
            rng.shuffle(items)
        chosen = select({g: pool[g] for g in groups}, prior[role])
        for s in starts:
            main[role, s] = sorted(
                i for (parent, _), i in chosen.items() if parent == s
            )
        for act in (1, 2, 3):
            eligible = [s for s, a in sorted(chosen) if a == act]
            for s in rng.sample(eligible, min(2, len(eligible))):
                check[role, s].append(chosen[s, act])

        def stats(plan, keys=keys, base=prior[role]):
            picked = Counter()
            for (s, _), i in plan.items():
                picked.update(keys[s, i])
            return {
                "distinct": len(picked),
                "previously_untried": len(set(picked) - set(base)),
                "singletons": sum(n == 1 for n in picked.values()),
            }

        result[role] = {
            "seen": len(all_ids),
            "untried_available": len(all_ids - set(prior[role])),
            "menus": len(pool),
            "changed": sum(old[g] != i for g, i in chosen.items()),
            "reservoir": stats(old),
            "coverage": stats(chosen),
        }
    return main, dict(check), result


def verify(tasks, records, menus):
    for role, s, path in tasks:
        natural, *branches = read(path)
        if natural != records[role, s]:
            raise ValueError("natural replay mismatch")
        opts = {i: len(o) for _, _, o, _, i in natural["picks"]}
        actual = [(g["fork"][0], *g["fork"][2:]) for g in branches]
        expected = [
            (i, r, a, opts[i])
            for i in menus[role, s]
            for r in range(4)
            for a in range(opts[i])
        ]
        if actual != expected:
            raise ValueError("missing legal intervention")


def gather():
    tasks = collect(OUT / "census", weights(SOURCE), STARTS, "cal", 10)
    records = {(r, s): read(p)[0] for r, s, p in tasks}
    main, check, result = schedule(records, history())
    print("coverage", result, flush=True)
    (OUT / "schedule.json").write_text(json.dumps(result, indent=2))
    for name, menus in [("train", main), ("confirm", check)]:
        tasks = collect(OUT / name, weights(SOURCE), STARTS, name, 10, menus=menus)
        verify(tasks, records, menus)
        (OUT / (name + ".complete")).write_text("ok\n")


if __name__ == "__main__":
    gather()
