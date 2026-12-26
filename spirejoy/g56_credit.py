"""Did cancelled intent change actual actions, holding the public prefix fixed?"""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import zip_longest
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g56_play import settings, stamp

SEEDS = range(152600000, 152600064)
PAIRS = (("base", "guard"), ("dual", "both"))


def facts(k, h, s):
    cmd, env = settings(k, h, s, False)
    env["SPIRE_TRAIL54"] = "1"
    if s < SEEDS.start + 2:
        env["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    if g["practice"] or g["retry"] or "cap" in g:
        raise ValueError("bad credit replay")
    return g["trace54"], {r[0]: r for r in g["probes51"]}


def prefix(a, b):
    (left, x), (right, y) = a, b
    stats = Counter(games=1)
    for j, (u, v) in enumerate(zip_longest(left, right)):
        if not u or not v or u[::2] != v[::2] or ((j in x) != (j in y)):
            raise ValueError("different observations before changed action")
        if j not in x:
            if u != v:
                raise ValueError("noncombat divergence")
            continue
        p, q = x[j], y[j]
        if p[:5] != q[:5] or p[-1] != u[1] or q[-1] != v[1]:
            raise ValueError("inconsistent decision")
        delta = np.asarray(q[5]) - np.asarray(p[5])
        if delta.min() < 0:
            raise ValueError("credit removed")
        diff = delta.sum(0)
        stats.update(
            menus=1, any_gain=int(diff.max() > 0), relative=int(np.ptp(diff) > 0)
        )
        if u != v:
            if diff[v[1]] <= diff[u[1]]:
                raise ValueError("change without relative gain")
            stats.update(
                changed=1, first_fight=int(p[1] == 0), first_turn=int(p[2] == 1)
            )
            break
    return stats


def trial(job):
    h, s, old, new = job
    return prefix(facts(old, h, s), facts(new, h, s))


def main(n):
    report = {"sources": {k: stamp(k) for pair in PAIRS for k in pair}}
    with ProcessPoolExecutor(n) as pool:
        for a, b in PAIRS:
            report[b] = {}
            for h in HEROES:
                jobs = [(h, s, a, b) for s in SEEDS]
                total = sum(pool.map(trial, jobs), Counter())
                report[b][h] = total
                print(b, h, total, flush=True)
    Path("results/graph56-credit.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
