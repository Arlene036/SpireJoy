"""Post hoc 2x2 for the two build paths, always using private-arm combat."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g28_eval import contrast
from g35_eval import timing
from g53_screen import execute
from g58_eval import file, read
from g58_play import TEST, settings, stamp
from joyrm.scratch27 import evaluate
from v8_collect import digest

# First component provides all non-draft actions, second provides CARD_REWARD.
MIX = {"draft": ("private", "full"), "other": ("swapBuild", "private")}
FIELDS = ("act1", "act2", "won", "complete_j", "floor")


def run(job):
    k, h, s = job
    build, card = MIX[k]
    c, e = settings(build, h, s, False)
    other, env = settings(card, h, s, False)
    if digest(Path(env["SPIRE_RELATION"])) != digest(Path(e["SPIRE_RELATION"])):
        raise ValueError("graph changed")
    c[-1] = other[-1]
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["practice"] or "cap" in g:
        raise ValueError("censored post-hoc test")
    v = evaluate(g)
    return {
        "opening": s,
        "act1": int(v["acts"] >= 1),
        "act2": int(v["acts"] >= 2),
        "won": v["won"],
        "complete_j": timing(g)["complete_j"],
        "floor": g["floor"],
        "picks": g["picks"],
    }


def summarize(rs):
    return {
        **{f: sum(r[f] for r in rs) / len(rs) for f in FIELDS},
        "skips": sum(p[2][p[3]][0] == 18 for r in rs for p in r["picks"]),
        "menus": sum(len(r["picks"]) for r in rs),
    }


def main(n):
    out = {
        "locks": {k: stamp(k) for k in ("private", "full", "swapBuild")},
        "code": digest(Path(__file__)),
    }
    ref = {k: read(k) for k in ("private", "swapBuild")}
    out["files"] = {k: digest(file(k)) for k in ref}
    with ProcessPoolExecutor(n) as pool:
        for h in HEROES:
            d = {k: rs[h] for k, rs in ref.items()}
            for k in MIX:
                d[k] = list(pool.map(run, [(k, h, s) for s in TEST]))
                print(h, k, summarize(d[k]), flush=True)
            for a, b in (("private", "draft"), ("other", "swapBuild")):
                for r, q in zip(d[a], d[b], strict=True):
                    if not (r["picks"] or q["picks"]):
                        if any(abs(r[f] - q[f]) > 1e-6 for f in FIELDS):
                            raise ValueError("changed game before draft")
                    elif (
                        not r["picks"]
                        or not q["picks"]
                        or r["picks"][0][:3] != q["picks"][0][:3]
                    ):
                        raise ValueError("changed first offer")
            out[h] = {
                "cells": {k: summarize(rs) for k, rs in d.items()},
                "paired": {
                    a + "-" + b: contrast(d[a], d[b], FIELDS)
                    for a, b in (
                        ("draft", "private"),
                        ("swapBuild", "other"),
                        ("other", "private"),
                        ("swapBuild", "draft"),
                    )
                },
            }
    Path("results/graph58-split.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
