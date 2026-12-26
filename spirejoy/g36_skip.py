"""One decision on the visited states of the strict and list policies, then self-play."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES
from g33_fixed import interval
from g35_skip import one
from g36_eval import POLICIES, lock
from g36_probe import split_gap
from g36_report import save
from v8_collect import digest

STARTS = range(126050000, 126050160)


def summarize(rows):
    p = np.array([x["on"] for x in rows])
    difference = np.array([0.5 * (x["gain"][2] + x["gain"][5]) for x in rows])
    mask = abs(difference) > 1e-9
    good = difference > 1e-9
    return {
        "menus": len(rows),
        "branches": 4 * sum(r["n"] for r in rows),
        "won": sum(x["wins"] for x in rows),
        "act1": sum(x["act1"] for x in rows),
        "positive": int(good.sum()),
        "higher_all_j": sum(int(min(x["repeat"]) > 1e-9) for x in rows),
        "skip_rate": interval(p),
        "q_skip_minus_take": interval(difference),
        "depth_skip_minus_take": interval([x["gain"][6] for x in rows]),
        "gap": split_gap(p[mask], good[mask]),
        "value_vs_constant": interval((p - p.mean()) * difference),
    }


def run(workers):
    data = {
        "inputs": len(STARTS),
        "code": {
            s: digest(Path(s))
            for s in ("g36_skip.py", "g35_skip.py", "g35_menus.py", "g36_probe.py")
        },
    }
    with ThreadPoolExecutor(workers) as pool:
        for k in ("joint", "list"):
            data[k] = {"model": lock(k)["model"]}
            for h in HEROES:
                rows = [
                    r for r in pool.map(one, [(POLICIES[k], h, s) for s in STARTS]) if r
                ]
                data[k][h] = summarize(rows)
                print(k, h, data[k][h], flush=True)
    save("-skip", data)


if __name__ == "__main__":
    run(int(sys.argv[1]))
