"""Select horizon only on development runs. Same number of turn slots per option."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, STREAM, encode, identity
from g53_screen import execute
from g65_play import configured as original
from g67_play import ARMS, folder
from g68_mix import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g68")
DEV = range(176010000, 176010128)
# depth allocation, neural-independent score mode, discount
PLANS = {
    "one": (4, 3, 0),
    "wide": (6, 3, 0),
    "long": (4, 28, 65),
    "robust": (4, 29, 65),
    "short": (2, 29, 45),
}
ACTOR = folder(ARMS["joint"])


def configured(f, h, s, stream, horizon, mode, graph=True, audit=False):
    c, e = original(f, h, s, stream, "one", mode, graph, audit)
    c[0] = BIN
    n, variant, discount = PLANS[horizon]
    e["SPIRE_BLIND51"] = f"3,{n},20,110,160,150,{variant},4"
    e["SPIRE_EXTRA54"] = str(discount)
    return c, e


def one(job):
    tag, h, s = job
    c, e = configured(ACTOR, h, s, STREAM, tag, "unit")
    if s < DEV.start + 3:
        e["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(c, e).stdout)
    if tag == "one" and s < DEV.start + 3:
        orig = original(ACTOR, h, s, STREAM, "one", "unit")
        if json.loads(execute(*orig).stdout) != g:
            raise ValueError("incompatible control")
    if (
        g["retry"]
        or g["practice"]
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError("invalid trajectory")
    r = evaluate(g, full=True)
    return {
        "seed": s,
        "hero": h,
        "won": int(g["won"]),
        "act1": int(r["acts"] >= 1),
        "act2": int(r["acts"] >= 2),
        "joy": r["joy"],
        "floor": g["floor"],
        "cap": int("cap" in g),
        "cleared": r["cleared"],
    }


def main(n):
    report = {
        "actor": identity(ACTOR),
        "design": digest(Path(__file__)),
        "binary": digest(BIN),
        "plans": PLANS,
        "cells": {},
        "dev": [DEV.start, len(DEV)],
    }
    with ThreadPoolExecutor(n) as pool:
        for tag in PLANS:
            data = list(pool.map(one, [(tag, h, s) for s in DEV for h in HEROES]))
            stats = report["cells"][tag] = {}
            for h in HEROES:
                rs = [x for x in data if x["hero"] == h]
                stats[h] = {
                    k: sum(x[k] for x in rs)
                    if k in ("won", "act1", "act2", "cap")
                    else mean(x[k] for x in rs)
                    for k in ("won", "act1", "act2", "cap", "floor", "joy", "cleared")
                }
            print(tag, stats, flush=True)
    Path("results/graph68-pilot.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
