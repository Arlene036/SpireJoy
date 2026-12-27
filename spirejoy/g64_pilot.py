"""Development-only planning controls. Every action gets at most 12 simulated turns."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, STREAM, encode, identity
from g53_screen import execute
from g56_policy import offset
from g60_pilot import configure
from g63_policy import path
from g64_mix import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g64")
DEV = range(168000000, 168000128)
PLANS = {
    # horizon discount, intervention, defense scale, continuation count
    "one": (0, 3, 20, 4),
    "two": (75, 3, 20, 2),
    "net": (75, 10, 20, 2),
    "spread": (0, 12, 20, 4),
    "both": (75, 11, 20, 2),
    "guard": (0, 12, 32, 4),
    "tempo": (0, 12, 13, 4),
    "sample": (0, 12, 20, 8),
}


def setup(folder, h, s, stream, plan, graph=True, audit=False):
    c, e = configure(folder, h, s, stream, "unit", graph, audit)
    c[0] = BIN
    extra, mode, block, repeats = PLANS[plan]
    e["SPIRE_BLIND51"] = f"3,{repeats},{block},110,160,150,{mode},4"
    e["SPIRE_EXTRA54"] = str(extra)
    return c, e


def one(job):
    key, h, s = job
    f = path("wide")
    c, e = setup(f, h, s, STREAM, key)
    if s < DEV.start + 2:
        e["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(c, e).stdout)
    if key == "one" and s < DEV.start + 4:
        ref = json.loads(execute(*configure(f, h, s, STREAM, "unit")).stdout)
        if g != dict(ref, restart62=0):
            raise ValueError("unit pilot mismatch")
    if (
        g["practice"]
        or g["retry"]
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError("bad game")
    v = evaluate(g, full=True)
    tally = Counter(
        n=1,
        floor=g["floor"],
        act1=int(v["acts"] >= 1),
        act2=int(v["acts"] >= 2),
        wins=v["won"],
        joy=v["joy"],
        caps=int("cap" in g),
    )
    for _, _, _, _, _, q, _, _ in g["probes51"]:
        bonus = offset(q)
        tally.update(
            menus=1,
            actions=len(bonus),
            deep=int((bonus <= -8).sum()),
            flat=int(np.ptp(bonus) == 0),
        )
    return tally


def main(n):
    out = {
        "actor": identity(path("wide")),
        "plan": PLANS,
        "source": digest(Path(__file__)),
        "binary": digest(BIN),
        "scores": {},
    }
    with ThreadPoolExecutor(n) as pool:
        for k in PLANS:
            a = list(pool.map(one, [(k, h, s) for s in DEV for h in HEROES]))
            p = out["scores"][k] = {}
            for i, h in enumerate(HEROES):
                m = Counter()
                for x in a[i::2]:
                    m.update(x)
                p[h] = m
                print(
                    k,
                    h,
                    m["act1"],
                    m["act2"],
                    round(m["joy"] / m["n"], 4),
                    round(m["deep"] / m["actions"], 3),
                    flush=True,
                )
    Path("results/graph64-pilot.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
