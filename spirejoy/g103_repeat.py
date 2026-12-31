"""Vary only the action stream on observed winning openings. Descriptive, post hoc."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import STREAM, encode
from g53_screen import execute
from g103_play import settings, stamp
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate
from v8_collect import digest

STREAMS = range(101001, 101065)


def replay(job):
    k, h, s, i = job
    c, e = settings(k, h, s, False)
    if e["SPIRE_STREAM"] != str(STREAM) or i == STREAM:
        raise ValueError("unexpected sampler")
    e["SPIRE_STREAM"] = str(i)
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"]:
        raise ValueError("not a fresh play")
    a = brief(g)["acts"]
    j = evaluate(g, full=True)["joy"]
    return {
        "act1": int(a >= 1),
        "act2": int(a >= 2),
        "cap": int("cap" in g),
        "won": int(g["won"]),
        "n": 1,
        "sum_j": j,
        "joy_win": int(g["won"] and j >= 0.7),
    }


def repeat(k, h, s, pool):
    counts = Counter()
    for x in pool.map(replay, [(k, h, s, i) for i in STREAMS]):
        counts.update(x)
    return {
        "key": k,
        "hero": h,
        "opening": s,
        "results": counts,
        "policy": stamp(k)["source"],
    }


if __name__ == "__main__":
    root = Path("results/graph103-wins.json")
    games = json.loads(root.read_text())["verified"]
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        data = [repeat(w["key"], w["hero"], w["opening"], pool) for w in games]
    Path("results/graph103-repeat.json").write_text(
        encode({"source": digest(Path(__file__)), "wins": digest(root), "check": data})
        + "\n"
    )
