"""Run only on the development seeds. All modes use the same scratch weights."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from g26_eval import HEROES
from g53_screen import execute
from g100_play import settings
from g101_runner import BIN
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate


def switch(e, mode, cost=130):
    cfg = e["SPIRE_BLIND51"].split(",")
    if cfg[6:] != ["35", "4"] or mode not in (35, 41, 42, 43, 44):
        raise ValueError((cfg, mode))
    cfg[4] = str(cost)
    cfg[6] = str(mode)
    e["SPIRE_BLIND51"] = ",".join(cfg)


def sim(task):
    k, h, s = task
    c, e = settings("cold", h, s, False)
    c[0] = BIN
    switch(e, *map(int, k.split("_")))
    g = json.loads(execute(c, e).stdout)
    if "cap" in g or g["practice"] or g["restart62"] or g["retry"]:
        raise ValueError("invalid")
    return [
        k,
        h,
        s,
        g["won"],
        brief(g)["acts"],
        g["floor"],
        evaluate(g, full=True)["joy"],
        g["end"],
    ]


if __name__ == "__main__":
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for row in pool.map(
            sim,
            [
                (k, h, int(sys.argv[3]) + s)
                for s in range(int(sys.argv[2]))
                for h in HEROES
                for k in sys.argv[4:]
            ],
        ):
            print(json.dumps(row), flush=True)
