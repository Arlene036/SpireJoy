"""A paired search screen on development openings only."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g106_play import settings, stamp
from g107_runner import BIN
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g107")
START = 261100000
N = 96
TRIALS = ((35, 65), (45, 65), (46, 65), (47, 65), (48, 65), (48, 90), (49, 90))
TEST = [s + i for s in (262100000, 262300000, 262500000, 262700000) for i in range(250)]


def variant(c, e, mode, gamma):
    fields = e["SPIRE_BLIND51"].split(",")
    if (
        fields[6:] != ["35", "4"]
        or mode not in (35, *range(45, 50))
        or not 0 <= gamma <= 100
    ):
        raise ValueError("search mode")
    c[0] = BIN
    fields[6] = str(mode)
    e.update(SPIRE_BLIND51=",".join(fields), SPIRE_EXTRA54=str(gamma))
    return c, e


def one(task):
    s, h, mode, gamma = task
    c, e = settings("saving", h, s, False)
    variant(c, e, mode, gamma)
    if s == START:
        e["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["practice"] or g["retry"] or g["restart62"]:
        raise ValueError("not a natural run")
    a = brief(g)["acts"]
    return {
        "act1": int(a >= 1),
        "act2": int(a >= 2),
        "win": int(g["won"]),
        "floor": g["floor"],
        "joy": evaluate(g, full=True)["joy"],
        "cap": int("cap" in g),
    }


def main(n):
    tasks = [
        (s, h, *cfg) for s in range(START, START + N) for h in HEROES for cfg in TRIALS
    ]
    if set(TEST) & {x[0] for x in tasks}:
        raise ValueError("overlap")
    counts = {h: {f"{m}-{g}": Counter() for m, g in TRIALS} for h in HEROES}
    with ThreadPoolExecutor(n) as pool:
        for i, (t, x) in enumerate(zip(tasks, pool.map(one, tasks), strict=True), 1):
            _, h, m, g = t
            counts[h][f"{m}-{g}"].update(x)
            if i % (len(TRIALS) * 2 * 24) == 0:
                print(
                    i,
                    [[z["act1"] for z in d.values()] for d in counts.values()],
                    flush=True,
                )
    out = {
        "n": N,
        "start": START,
        "source": digest(Path(__file__)),
        "runner": digest(BIN),
        "reference": stamp("saving"),
        "data": counts,
    }
    Path("results/graph107-dev.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
