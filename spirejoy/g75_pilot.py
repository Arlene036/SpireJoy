"""Decompose combat lookahead changes on scratch development starts."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, STREAM, encode
from g53_screen import execute
from g73_play import configured as parent
from g74_mix import BIN
from joyrm.settled30 import evaluate
from v8_collect import digest

BASE = Path("runs/g75")
DEV = range(190010000, 190010128)
ROOT = Path("runs/g74/rank/step64")
PLANS = {
    # world count, first-turn width, block, potion cost, continuation/aggregation
    "old": (3, 4, 20, 160, 29),
    "broad": (3, 4, 20, 160, 31),
    "clip": (3, 4, 20, 160, 33),
    "defend": (3, 4, 30, 160, 33),
    "supply": (3, 4, 20, 130, 33),
    "block": (3, 4, 30, 130, 33),
    "spend": (3, 4, 30, 60, 33),
    "protect": (3, 4, 48, 130, 33),
    "lean": (2, 3, 30, 130, 33),
}


def configured(f, h, s, stream, plan, mode, graph=True, audit=False):
    c, e = parent(f, h, s, stream, "split", mode, graph, audit)
    c[0] = BIN
    n, m, d, p, v = PLANS[plan]
    e["SPIRE_BLIND51"] = f"{n},{m},{d},110,{p},150,{v},4"
    return c, e


def one(job):
    plan, h, s = job
    c, e = configured(ROOT, h, s, STREAM, plan, "unit")
    if s == DEV.start:
        e["SPIRE_CHECK51"] = "1"
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["practice"] or g["restart62"]:
        raise ValueError("unexpected restart")
    v = evaluate(g, full=True)
    return [
        int(v["acts"] >= 1),
        int(v["acts"] >= 2),
        int(g["won"]),
        v["joy"],
        v["cleared"],
        g["floor"],
        int("cap" in g),
    ]


def run(n):
    out = {
        "actor": digest(ROOT / "scratch.pt"),
        "runner": digest(BIN),
        "code": digest(Path(__file__)),
        "plans": PLANS,
        "fields": ["act1", "act2", "won", "joy", "cleared", "floor", "caps"],
        "count": len(DEV),
        "results": {},
    }
    with ProcessPoolExecutor(n) as pool:
        for k in PLANS:
            rs = list(pool.map(one, [(k, h, s) for s in DEV for h in HEROES]))
            by = {
                h: [
                    sum(v) if j in (0, 1, 2, 6) else fmean(v)
                    for j, v in enumerate(zip(*rs[i::2], strict=True))
                ]
                for i, h in enumerate(HEROES)
            }
            out["results"][k] = by
            print(k, [[round(x, 4) for x in m] for m in by.values()], flush=True)
    Path("results/graph75-pilot.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    run(int(sys.argv[1]))
