"""Exploratory reward ordering check one eligible encounter before the deepest one."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__":
    from g57_uid import install

    install()

import g110_hold as held
from g26_eval import HEROES, encode
from g110_bank import BASE
from g110_conflict import summarize
from g110_deep import read
from g110_play import CELLS
from v8_collect import digest

ACTORS = ("parent", *CELLS)
REPS = 8
RESULT = Path("results/graph110-earlier.json")


def earlier(path):
    point = next((len(c) for t, c, *_ in held.points(path) if t == "first"), None)
    if point is None:
        return None
    i = max(i for i, g in enumerate(path["gates"]) if g[0] <= point)
    prev = {
        "actions": path["actions"][: path["gates"][i][0]],
        "gates": path["gates"][:i],
    }
    return next((p for p in held.points(prev) if p[0] == "first"), None)


def tasks(rows):
    jobs = []
    for r in rows:
        p = earlier(r["best"])
        if p is None:
            continue
        kind, cut, act, floor = p
        for i in range(REPS):
            jobs.append((r["hero"], r["opening"], kind, act, floor, 110850000 + i, cut))
    return jobs


def path(k):
    return BASE / ("earlier-" + k + ".json")


def report(pool=None):
    jobs = tasks(read(True))
    source = digest(Path(__file__))
    base = held.lock
    result = {"source": source, "actors": {}, "files": {}, "reps": REPS}
    with patch.multiple(
        held, path=path, REPS=REPS, lock=lambda k: base(k) | {"extra": source}
    ):
        for k in ACTORS:
            data = held.one(k, jobs, pool)
            group = {}
            for h in HEROES:
                a = summarize(data, h)
                trials = [v for key, r in data.items() if key[0] == h for v in r]
                a.update(
                    attempts=len(trials),
                    valid=sum(x[6] for x in trials),
                    clears=sum(x[2] for x in trials),
                    wins=sum(x[0] for x in trials),
                )
                group[h] = a
            result["actors"][k] = group
            result["files"][k] = digest(path(k))
            if pool:
                print(
                    k,
                    [
                        (a["eligible"], a["clears"], a["attempts"])
                        for a in group.values()
                    ],
                    flush=True,
                )
    return result


if __name__ == "__main__":
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        RESULT.write_text(encode(report(pool)) + "\n")
