"""Separate combat sampling from the learned policy. Development diagnostic only."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g95_play import BASE, TEST, settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest

TEMPS = ("1", "0.3", "1.5")
DEV = range(233100000, 233100128)
ARMS = ("practice", "full")


def one(job):
    k, h, s, t = job
    c, e = settings(k, h, s, False)
    e["SPIRE_FAMILIES60"] = t + ",1,1"
    g = json.loads(execute(c, e).stdout)
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid pilot")
    if (
        s == DEV.start
        and t == "1"
        and g != json.loads(execute(*settings(k, h, s, False)).stdout)
    ):
        raise ValueError("not the reference")
    r = evaluate(g, full=True)
    return {
        "floor": g["floor"],
        "act1": int(r["acts"] > 0),
        "act2": int(r["acts"] > 1),
        "win": int(r["won"]),
        "J": r["joy"],
        "joy_win": int(r["won"] and r["joy"] >= 0.70),
        "caps": int("cap" in g),
    }


def meta(k):
    return {
        "source": digest(Path(__file__)),
        "model": stamp(k),
        "start": DEV.start,
        "n": len(DEV),
    }


def collect(k, n):
    if k not in ARMS or set(DEV) & set(TEST):
        raise ValueError("invalid pilot")
    data = meta(k)
    with ProcessPoolExecutor(n) as pool:
        for t in TEMPS:
            x = list(pool.map(one, [(k, h, s, t) for s in DEV for h in HEROES]))
            data[t] = {h: x[i::2] for i, h in enumerate(HEROES)}
            print(
                k, t, [sum(r["act1"] for r in data[t][h]) for h in HEROES], flush=True
            )
    (BASE / (k + ".dev")).write_text(encode(data))


def aggregate():
    out = {}
    for k in ARMS:
        trial = json.loads((BASE / (k + ".dev")).read_text())
        if any(trial[key] != v for key, v in meta(k).items()):
            raise ValueError("pilot changed")
        out[k] = meta(k)
        for h in HEROES:
            out[k][h] = {}
            ref = trial["1"][h]
            for t in TEMPS:
                r = trial[t][h]
                if len(r) != len(DEV):
                    raise ValueError("incomplete panel")
                out[k][h][t] = {
                    "total": {key: sum(x[key] for x in r) for key in r[0]},
                    "change": {
                        key: paired(
                            [x[key] - y[key] for x, y in zip(r, ref, strict=True)]
                        )
                        for key in r[0]
                    },
                }
    Path("results/graph95-temperature.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        aggregate()
    else:
        collect(sys.argv[1], int(sys.argv[2]))
