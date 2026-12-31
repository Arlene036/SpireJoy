"""Verify matched development cells, unchanged controls and hidden-order isolation."""

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g100_play import settings as previous
from g101_play import BASE, TEST, settings
from g101_screen import sim
from v8_collect import digest


def replay(key, h, s):
    c, e = previous(key, h, s, False)
    d, f = settings(key, h, s, False)
    if c[1:] != d[1:] or e != f:
        raise ValueError("uncontrolled change")
    return execute(c, e).stdout == execute(d, f).stdout


def summarize(tag, begin, n, cells):
    log = BASE / (tag + ".log")
    rows = list(map(json.loads, log.read_text().splitlines()))
    plan = [(k, h, s) for s in range(begin, begin + n) for h in HEROES for k in cells]
    if [(k, h, s) for k, h, s, *_ in rows] != plan or set(
        range(begin, begin + n)
    ) & set(TEST):
        raise ValueError("misaligned pilot")
    # Re-run the initial two pairs with the final executable.
    for args, ref in zip(plan[: 4 * len(cells)], rows, strict=False):
        if sim(args) != ref:
            raise ValueError("pilot changed")
    out = {k: {h: Counter() for h in HEROES} for k in cells}
    for k, h, _, w, a, f, j, _ in rows:
        out[k][h].update(
            n=1, wins=int(w), act1=int(a >= 1), act2=int(a >= 2), floor=f, joy=j
        )
    return {"cells": out, "file": digest(log)}


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        checks = list(
            pool.map(
                lambda x: replay(*x),
                [
                    (k, h, 247500000 + i)
                    for h in HEROES
                    for k in ("fixed", "cold", "binary")
                    for i in range(4)
                ],
            )
        )
    if not all(checks):
        raise ValueError("control drift")
    out = {
        "source": digest(Path(__file__)),
        "identical_games": len(checks),
        "search": summarize("pilot", 247100000, 180, ["35", "41", "42", "43", "44"]),
        "cost": summarize(
            "cost", 247200000, 160, ["35", "35_0", "35_300", "35_1001", "44_1001"]
        ),
    }
    Path("results/graph101-dev.json").write_text(encode(out) + "\n")
