"""Training-independent development screen on the self-trained stage-one actor."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from g26_eval import HEROES, STREAM, encode
from g53_screen import execute
from g69_play import ARMS, folder, stamp
from g69_play import configured as parent
from g70_mix import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g70")
DEV = range(180010000, 180010160)
FOLDER = folder(ARMS["base"])
# Search only. All use family temperature 1. No changes to the graph or J.
PLANS = {
    "old": (4, 20, 110, 160, 29),
    "width": (4, 20, 110, 160, 31),
    "future": (4, 20, 110, 160, 32),
    "cap": (4, 20, 110, 160, 33),
    "guard": (4, 30, 110, 130, 32),
    "block": (4, 30, 110, 130, 33),
    "now": (8, 20, 110, 160, 29),
}


def configured(f, h, s, stream, plan, mode, graph=True, audit=False):
    cmd, env = parent(f, h, s, stream, "split", mode, graph, audit)
    cmd[0] = BIN
    w, b, k, u, d = PLANS[plan]
    env["SPIRE_BLIND51"] = f"3,{w},{b},{k},{u},150,{d},4"
    return cmd, env


def one(job):
    name, h, s = job
    cmd, env = configured(FOLDER, h, s, STREAM, name, "unit")
    if s < DEV.start + 3:
        env["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(cmd, env).stdout)
    if (
        name == "old"
        and s < DEV.start + 3
        and g
        != json.loads(execute(*parent(FOLDER, h, s, STREAM, "split", "unit")).stdout)
    ):
        raise ValueError("control differs")
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"]
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError("invalid start")
    r = evaluate(g, full=True)
    return {
        "h": h,
        "s": s,
        "first": int(r["acts"] >= 1),
        "second": int(r["acts"] >= 2),
        "win": int(g["won"]),
        "floor": g["floor"],
        "J": r["joy"],
        "caps": int("cap" in g),
    }


def run(n):
    out = {
        "code": digest(Path(__file__)),
        "binary": digest(BIN),
        "patch": digest(Path("g70_mix.py")),
        "actor": stamp("base"),
        "dev": [DEV.start, len(DEV)],
        "plans": PLANS,
        "cells": {},
    }
    with ThreadPoolExecutor(n) as pool:
        for key in PLANS:
            games = list(pool.map(one, [(key, h, s) for s in DEV for h in HEROES]))
            table = out["cells"][key] = {}
            for h in HEROES:
                rs = [x for x in games if x["h"] == h]
                table[h] = {
                    k: (mean if k in ("J", "floor") else sum)(r[k] for r in rs)
                    for k in ("first", "second", "win", "floor", "J", "caps")
                }
            print(key, table, flush=True)
    Path("results/graph70-pilot.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
