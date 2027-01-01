"""Offline sensitivity of the full-run threshold to late engine activation."""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g53_screen import execute
from g123_play import BASE, read, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

ARMS = ("parent", "joint")
RAW = BASE / "threshold-replay.jsonl"
OUT = Path("results/graph123-ceiling.json")


def ceiling(values, n):
    """Upper bound with observed length and every last n fight scores replaced by one."""
    if not 0 < n <= len(values) or not all(0 <= x <= 1 + 1e-10 for x in values):
        raise ValueError("invalid fight history")
    return (sum(values[:-n]) + n) / len(values)


def jobs():
    for k in ARMS:
        data = read(k)
        for h in HEROES:
            for r in data[h]:
                if r["reached2boss"]:
                    yield k, h, r


def evaluate(job):
    k, h, r = job
    c, e = settings(k, h, r["opening"], False)
    g = json.loads(execute(c, e).stdout)
    if (
        any(g[a] != r[a] for a in ("won", "floor", "picks"))
        or g["practice"]
        or g["restart62"]
        or g["retry"]
    ):
        raise ValueError("unmatched replay")
    fights = [g["bosses"][str(i)] for i in range(len(g["bosses"]))]
    return [
        k,
        h,
        r["opening"],
        [scalar(credit(b, limit=window(b, True))[0]) for b in fights],
    ]


def report():
    d = {
        "code": digest(Path(__file__)),
        "data": digest(RAW),
        "actors": {k: stamp(k) for k in ARMS},
    }
    results = {(k, h): [] for k in ARMS for h in HEROES}
    for (k, h, r), s in zip(jobs(), RAW.read_text().splitlines(), strict=True):
        a, b, i, v = json.loads(s)
        if (
            (a, b, i) != (k, h, r["opening"])
            or len(v) != r["fights"]
            or not math.isclose(fmean(v), r["complete_j"], abs_tol=1e-8)
        ):
            raise ValueError("changed records")
        results[k, h].append(v)
    for (k, h), xs in results.items():
        d.setdefault(k, {})[h] = {
            "n": len(xs),
            "joint_threshold": sum(fmean(v) >= 0.7 for v in xs),
            "max": max(map(fmean, xs), default=None),
            "suffix": {
                str(n): {
                    "tail_meets": sum(fmean(v[-n:]) >= 0.7 for v in xs),
                    "upper_meets": sum(ceiling(v, n) >= 0.7 for v in xs),
                    "best_upper": max((ceiling(v, n) for v in xs), default=None),
                }
                for n in [1, 4, 8]
                if xs and min(map(len, xs)) >= n
            },
        }
    return d


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool, RAW.open("w") as f:
        for rec in pool.map(evaluate, jobs()):
            print(encode(rec), file=f)
    OUT.write_text(encode(report()) + "\n")
