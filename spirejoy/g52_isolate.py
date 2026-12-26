"""Roll out the graph paths separately and compare both against no graph and their sum."""

import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g28_eval import contrast
from g44_report import graph_effect
from g52_eval import jobs
from g52_play import BASE, check, lock, setup
from g52_report import load as read
from joyrm.settled30 import evaluate
from v8_collect import digest

KEYS = ["internal", "internal_off", "fixed_only", "learned_only"]


def prepare():
    meta = json.loads((BASE / "internal/training.json").read_text())
    if meta["source"]["no_offset"] != digest(Path("g52_ablate.py")):
        raise ValueError("source changed")
    s = json.loads((BASE / "tuned/edges.json").read_text())
    (BASE / "fixed_only.json").write_text(encode({"coefficients": s["coefficients"]}))
    (BASE / "learned_only.json").write_text(encode(dict(s, coefficients=[0.0] * 10)))
    return {
        "parent": lock("split52"),
        "tuned": check(BASE / "tuned"),
        "internal": check(BASE / "internal"),
        "code": digest(Path(__file__)),
    }


def command(key, h, s):
    cmd, env = setup("split52", h, s, audit=False)
    internal = key.startswith("internal")
    d = BASE / ("internal" if internal else "tuned")
    cmd[2], cmd[-1] = d / "combat.e2ew", d / "build.e2ew"
    env["SPIRE_RELATION"] = str(
        d / ("off.json" if key.endswith("_off") else "edges.json")
        if internal
        else BASE / (key + ".json")
    )
    return cmd, env


def replay(job):
    key, h, s = job
    cmd, env = command(key, h, s)
    g = json.loads(subprocess.check_output(cmd, env=env, timeout=180))
    if g["probes51"] or g["practice"] or g["retry"] or "cap" in g:
        raise ValueError("invalid replay")
    v = evaluate(g, full=True)
    return {
        "opening": s,
        "hero": h,
        "picks": g["picks"],
        "act1": int(v["acts"] > 0),
        "act2": int(v["acts"] > 1),
        "floor": g["floor"],
        "won": int(g["won"]),
        "complete_j": v["joy"],
    }


def analyze(a, b):
    return {
        h: {
            "changed": graph_effect(a[h], b[h]),
            "effect": contrast(a[h], b[h], ("won", "act1", "floor", "complete_j")),
        }
        for h in HEROES
    }


def main(n):
    source = prepare()
    data = {key: read(key) for key in ("split52", "tuned52", "tunedoff52")}
    for key in KEYS:
        dst = BASE / (key + ".out")
        with ProcessPoolExecutor(n) as pool:
            rows = list(pool.map(replay, jobs(key)))
        dst.write_text(encode(rows))
        data[key] = {h: [r for r in rows if r["hero"] == h] for h in HEROES}
        print(key, len(rows), flush=True)
    if source != prepare():
        raise ValueError("source changed mid-test")
    result = {
        "source": source,
        "data": {k: digest(BASE / (k + ".out")) for k in KEYS},
        "cells": {
            k: {
                h: {
                    **{m: sum(r[m] for r in rows) for m in ("act1", "act2", "won")},
                    "floor": sum(r["floor"] for r in rows) / len(rows),
                    "J": sum(r["complete_j"] for r in rows) / len(rows),
                    "n": len(rows),
                }
                for h, rows in group.items()
            }
            for k, group in data.items()
        },
        "contrasts": {
            k + "-" + ref: analyze(data[k], data[ref])
            for k, ref in [
                ("internal", "internal_off"),
                ("fixed_only", "tunedoff52"),
                ("learned_only", "tunedoff52"),
                ("fixed_only", "tuned52"),
                ("learned_only", "tuned52"),
            ]
        },
        "training": {
            h: contrast(
                data["internal"][h],
                data["split52"][h],
                ("won", "act1", "floor", "complete_j"),
            )
            for h in HEROES
        },
    }
    Path("results/graph52-isolate.json").write_text(encode(result) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
