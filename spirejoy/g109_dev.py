"""A paired search screen on development openings only."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g101_runner import BIN
from g108_play import settings, stamp
from g109_bank import TEST
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate
from v8_collect import digest

START = 265700000
N = 72
TRIALS = ((30, 65), (16, 65), (45, 65), (30, 25), (30, 90), (20, 90), (45, 25))


def variant(e, block, gamma):
    fields = e["SPIRE_BLIND51"].split(",")
    if (
        fields[2:] != ["30", "110", "1001", "150", "35", "4"]
        or (block, gamma) not in TRIALS
    ):
        raise ValueError("search mode")
    fields[2] = str(block)
    e.update(SPIRE_BLIND51=",".join(fields), SPIRE_EXTRA54=str(gamma))


def one(task):
    s, h, mode, gamma = task
    c, e = settings("saving", h, s, False)
    variant(e, mode, gamma)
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
    Path("results/graph109-dev.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
