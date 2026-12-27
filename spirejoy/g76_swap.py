"""Post-hoc tower exchange. First key controls build. Second controls combat."""

import json
import sys

if __name__ in ("__main__", "__mp_main__"):
    from g57_uid import install

    install()

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g28_eval import contrast
from g65_panel import paired
from g67_eval import replay
from g76_eval import file, jobs, read
from g76_play import ARMS, BASE, settings, stamp
from v8_collect import digest

METRICS = ("act1", "act2", "won", "complete_j", "floor", "high", "cap")


def crossed(key, h, s, audit=True):
    build, combat = key.split("-")
    c, e = settings(build, h, s, audit)
    other, env = settings(combat, h, s, audit)
    if (
        c[:1] + c[3:-1] != other[:1] + other[3:-1]
        or c[-1] != c[1]
        or c[2].name != "combat.e2ew"
        or any(
            e[k] != v
            for k, v in env.items()
            if k.startswith("SPIRE_") and k != "SPIRE_RELATION"
        )
        or digest(Path(e["SPIRE_RELATION"])) != digest(Path(env["SPIRE_RELATION"]))
    ):
        raise ValueError("uncontrolled intervention")
    c[2] = other[2]
    return c, e


def run(job):
    x = replay(job, crossed, ARMS)
    return {k: x[k] for k in ("hero", "opening", "trace54", *METRICS)}


def collect(key, workers):
    dest = BASE / (key + ".swap")
    header = {
        "sources": [stamp(k) for k in key.split("-")],
        "code": digest(Path(__file__)),
    }
    if not dest.exists():
        dest.write_text(encode(header) + "\n")
    with dest.open() as f:
        if json.loads(next(f)) != header:
            raise ValueError("stale source")
        data = list(map(json.loads, f))
    target = jobs(key)
    if len(data) < len(target):
        with ProcessPoolExecutor(workers) as pool, dest.open("a") as out:
            for v in pool.map(run, target[len(data) :]):
                if v["cap"] and run((key, v["hero"], v["opening"])) != v:
                    raise ValueError("censored replay mismatch")
                print(encode(v), file=out, flush=True)
                data.append(v)
    if [(key, r["hero"], r["opening"]) for r in data] != target:
        raise ValueError("wrong trajectory")
    print(key, len(data), flush=True)
    return {h: [r for r in data if r["hero"] == h] for h in HEROES}


def report(workers):
    out = {"code": digest(Path(__file__)), "inputs": {}, "comparisons": {}}
    full = read("full")
    out["inputs"]["full"] = digest(file("full"))
    for k in ("base", "strict"):
        other = read(k)
        out["inputs"][k] = digest(file(k))
        b = "full-" + k
        c = k + "-full"
        arms = {k: other, b: collect(b, workers), c: collect(c, workers), "full": full}
        for key in (b, c):
            out["inputs"][key] = digest(BASE / (key + ".swap"))
        out["comparisons"][k] = {}
        for h in HEROES:
            for parent in (k, "full"):
                if (
                    run((parent + "-" + parent, h, arms[parent][h][0]["opening"]))[
                        "trace54"
                    ]
                    != arms[parent][h][0]["trace54"]
                ):
                    raise ValueError("factual mismatch")
            rows = {key: a[h] for key, a in arms.items()}
            cells = {
                key: {m: float(np.mean([x[m] for x in rs])) for m in METRICS}
                for key, rs in rows.items()
            }
            effects = {
                a + "/" + t: contrast(rows[a], rows[t], METRICS)
                for a, t in ((b, k), (c, k), ("full", b), ("full", c))
            }
            interaction = {
                m: paired(
                    [
                        f[m] - x[m] - y[m] + z[m]
                        for z, x, y, f in zip(*rows.values(), strict=True)
                    ]
                )
                for m in METRICS
            }
            out["comparisons"][k][h] = {
                "cells": cells,
                "effects": effects,
                "interaction": interaction,
            }
    Path("results/graph76-swap.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    n = int(sys.argv[1])
    if sys.argv[2:]:
        for name in sys.argv[2:]:
            collect(name, n)
    else:
        report(n)
