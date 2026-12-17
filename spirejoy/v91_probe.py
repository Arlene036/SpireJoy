"""Exploratory follow-up for uncovered options. These rows never enter training."""

import json
from collections import defaultdict

from v9_collect import ROLES, collect, read, weights
from v91_collect import OUT, SOURCE, STARTS, history, offered, schedule, verify


def missing(records, prior, main):
    # Greedy set cover among menus skipped in the equal-budget experiment.
    groups = []
    for role in ROLES:
        covered = set(prior[role])
        pool = {}
        for s in STARTS:
            for act, _, options, _, index in records[role, s]["picks"]:
                keys = offered(options)
                if index in main[role, s]:
                    covered.update(keys)
                else:
                    pool[s, act, index] = keys
        while pool:
            best = max(pool, key=lambda p: len(pool[p] - covered))
            if not pool[best] - covered:
                break
            covered.update(pool.pop(best))
            s, act, index = best
            # The actor can branch at one menu per act in each pass.
            for g in groups:
                if (role, s, act) not in g:
                    break
            else:
                g = {}
                groups.append(g)
            g[role, s, act] = index
    passes = []
    for g in groups:
        menus = defaultdict(list)
        for (role, s, act), i in sorted(g.items()):
            menus[role, s].append(i)
        passes.append(dict(menus))
    return passes


def run():
    records = {
        (r, s): read(OUT / "census" / f"{r}-{s}.gz")[0] for s in STARTS for r in ROLES
    }
    prior = history()
    main, _, _ = schedule(records, prior)
    actual = json.loads((OUT / "train" / "config.json").read_text())[-1]
    if main != {(r, s): indices for r, s, indices in actual}:
        raise ValueError("training schedule changed")
    todo = missing(records, prior, main)
    print("additional menus", todo, flush=True)
    for n, menus in enumerate(todo):
        tasks = collect(
            OUT / f"probe-{n}", weights(SOURCE), STARTS, "confirm", 3, menus=menus
        )
        verify(tasks, records, menus)
    (OUT / "probe.complete").write_text(str(len(todo)))


if __name__ == "__main__":
    run()
