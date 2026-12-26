"""Start from the first floor. Store seed addresses for naturally reached positions."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_play import settings, stamp
from g53_screen import execute
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g54")
START = 148100000
TRAIN = 2560
N = 3072
TEST = [
    base + i
    for base in [149100000, 149300000, 149500000, 149700000]
    for i in range(250)
]


def jobs():
    return [(h, START + i) for i in range(N) for h in HEROES]


def source():
    return {
        "source": stamp("team"),
        "code": digest(Path(__file__)),
        "plan": digest(Path("GRAPH54_PLAN.md")),
    }


def receipt(g):
    v = evaluate(g, full=True)
    if (
        g["retry"]
        or g["practice"]
        or ("cap" in g and (g["cap"][0] != "turns" or v["won"]))
    ):
        raise ValueError("abnormal run")
    return [v["acts"], v["won"], g["floor"], g["end"], int("cap" in g), v["joy"]]


def game(t):
    h, s = t
    g = json.loads(execute(*settings("team", h, s, audit=False)).stdout)
    return [h, s, *receipt(g)]


def records(p, partial=False):
    with p.open() as f:
        if json.loads(next(f)) != source():
            raise ValueError("modified actor")
        data = list(map(json.loads, f))
    expected = jobs()
    if [(x[0], x[1]) for x in data] != (expected[: len(data)] if partial else expected):
        raise ValueError("prefixes")
    return data


def load():
    return records(BASE / "roots.jsonl")


def collect(n):
    p = BASE / "roots.jsonl"
    if p.exists():
        load()
        return
    tmp = p.with_suffix(".partial")
    prev = records(tmp, True) if tmp.exists() else []
    with ProcessPoolExecutor(n) as pool, tmp.open("a") as f:
        if not f.tell():
            print(encode(source()), file=f, flush=True)
        for row in pool.map(game, jobs()[len(prev) :]):
            prev.append(row)
            print(encode(row), file=f, flush=True)
            if len(prev) % 512 == 0:
                print(
                    len(prev),
                    [
                        (
                            sum(r[2] >= 1 for r in prev if r[0] == h),
                            sum(r[2] >= 2 for r in prev if r[0] == h),
                            sum(r[3] for r in prev if r[0] == h),
                        )
                        for h in HEROES
                    ],
                    flush=True,
                )
    records(tmp)
    tmp.replace(p)


if __name__ == "__main__":
    collect(int(sys.argv[1]))
