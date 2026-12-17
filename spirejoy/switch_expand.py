"""Collect all missing anonymous types from natural training menus.

This separate extension is planned without rewards or policy logits. One
continuation per legal option gives exposure, not a reliable preference label.
"""

import argparse
from collections import Counter, defaultdict

from switch_collect import ROOT, SOURCE, TRAIN, files
from v9_collect import ROLES, collect, read


def cover(known, screens):
    """Greedy set cover, then balance the count of new screens per start."""
    missing = set().union(*screens.values()) - set(known)
    count = Counter()
    picked = []
    while missing:

        def rank(item):
            (start, _), options = item
            return len(missing.intersection(options)), -count[start]

        key, choices = max(screens.items(), key=rank)
        count[key[0]] += 1
        missing.difference_update(choices)
        picked.append(key)
    return picked


def schedule():
    plan = defaultdict(list)
    info = {}
    for role in ROLES:
        known = set()
        screens = {}
        menus = {}
        for s in TRAIN:
            key = f"{role}-{s}"
            g, *branches = read(SOURCE / f"{key}.gz")
            roots = {b["fork"][0] for b in branches}
            for _, _, opts, _, i in g["picks"]:
                tags = {token for kind, token in opts if kind == 17}
                if i in roots:
                    known.update(tags)
                elif len(opts) > 1:
                    screens[key, i] = tags
                    menus[key, i] = len(opts)
        extra = cover(known, screens)
        for key, i in extra:
            plan[key].append(i)
        info[role] = {
            "before": len(known),
            "after": len(known.union(*screens.values())),
            "menus": len(extra),
            "options": sum(menus[q] for q in extra),
        }
    return [
        {k: indices[j] for k, indices in plan.items() if j < len(indices)}
        for j in range(max(map(len, plan.values()), default=0))
    ], info


def run(jobs):
    paths = files()
    todo, info = schedule()
    print(info, flush=True)
    for j, roots in enumerate(todo):
        out = ROOT / "extra" / str(j)
        collect(
            out,
            paths[:2],
            TRAIN,
            "sweep",
            jobs,
            roots=roots,
            sparse=True,
            after=paths[2:],
        )
        for key, idx in roots.items():
            old = read(SOURCE / f"{key}.gz")[0]
            main, *runs = read(out / f"{key}.gz")
            act, _, opts, _, _ = next(r for r in old["picks"] if r[-1] == idx)
            expected = [[idx, act, 0, i, len(opts)] for i in range(len(opts))]
            if main != old or [g["fork"] for g in runs] != expected:
                raise ValueError("changed main or incomplete extension")
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, default=4)
    args = p.parse_args()
    run(args.jobs)
