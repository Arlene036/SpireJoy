"""Exploratory post-test factorial inference. Swap whole tower exports, never optimizer states."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g94_eval import file, read
from g94_play import BASE, TEST, settings, stamp
from joyrm.settled30 import evaluate
from v8_collect import digest

ARMS = ("practice", "full")
OUT = Path("results/graph94-swap.json")
PLAN = Path("GRAPH94_SWAP.md")
FIELDS = ("act1", "act2", "won", "joy_win", "complete_j", "floor", "cap")


def crossed(build, combat, h, s):
    if build not in ARMS or combat not in ARMS:
        raise ValueError("unknown weight source")
    cmd, env = settings(build, h, s, False)
    other, config = settings(combat, h, s, False)
    if cmd[-1] != cmd[1] or other[-1] != other[1] or cmd[0] != other[0]:
        raise ValueError("unknown independent draft tower")
    if digest(Path(env["SPIRE_RELATION"])) != digest(Path(config["SPIRE_RELATION"])):
        raise ValueError("inconsistent graphs")

    def controlled(e):
        return {
            k: v
            for k, v in e.items()
            if k.startswith("SPIRE_") and k != "SPIRE_RELATION"
        }

    if controlled(env) != controlled(config):
        raise ValueError("inconsistent search or sampling")
    cmd[2] = other[2]
    return cmd, env


def run(job):
    g = json.loads(execute(*crossed(*job)).stdout)
    if (
        g["retry"]
        or g["practice"]
        or g["restart62"]
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("invalid run")
    v = evaluate(g, full=True)
    return {
        "act1": int(v["acts"] >= 1),
        "act2": int(v["acts"] >= 2),
        "won": v["won"],
        "joy_win": int(v["won"] and v["joy"] >= 0.70),
        "complete_j": v["joy"],
        "floor": g["floor"],
        "cap": int("cap" in g),
    }


def inspect(task):
    result = run(task)
    if result["cap"] and run(task) != result:
        raise ValueError("capped replay drift")
    return {"job": task, "result": result}


def effects(arrays):
    pp, pf, fp, ff = [np.asarray(v, dtype=float) for v in arrays]
    return {
        "build": paired(((ff - pf) + (fp - pp)) / 2),
        "combat": paired(((ff - fp) + (pf - pp)) / 2),
        "interaction": paired((ff - pf) - (fp - pp)),
        "full_minus_practice": paired(ff - pp),
    }


def main(n):
    snapshots = {k: read(k) for k in ARMS}
    for by in snapshots.values():
        for rs in by.values():
            for r in rs:
                r["joy_win"] = int(r["won"] and r["complete_j"] >= 0.70)
    stamp94 = {
        "source": digest(Path(__file__)),
        "plan": digest(PLAN),
        "actors": {k: stamp(k) for k in ARMS},
        "inputs": {k: digest(file(k)) for k in ARMS},
    }
    results = {}
    for key in ARMS:
        for hero in HEROES:
            control = snapshots[key][hero][0]
            if any(
                abs(control[t] - val) > 1e-7
                for t, val in run((key, key, hero, TEST[0])).items()
            ):
                raise ValueError("control drift")
    for b in ARMS:
        for c in ARMS:
            if b == c:
                results[b, c] = snapshots[b]
                continue
            path = BASE / f"{b}-{c}.swap"
            items = []
            tasks = [[b, c, h, s] for s in TEST for h in HEROES]
            if path.exists():
                with path.open() as f:
                    if json.loads(next(f)) != stamp94:
                        raise ValueError("panel changed")
                    items = list(map(json.loads, f))
            if n and len(items) < len(tasks):
                with ProcessPoolExecutor(n) as pool, path.open("a") as f:
                    if not f.tell():
                        print(encode(stamp94), file=f)
                    for item in pool.map(inspect, tasks[len(items) :]):
                        items.append(item)
                        print(encode(item), file=f, flush=True)
                        if len(items) % 500 == 0:
                            print(b, c, len(items), flush=True)
            if [x["job"] for x in items] != tasks:
                raise ValueError("missing trials")
            results[b, c] = {
                h: [x["result"] for x in items if x["job"][2] == h] for h in HEROES
            }
    report = {"lock": stamp94, "n": len(TEST)}
    for h in HEROES:
        cells = {
            "-".join(k): {t: sum(r[t] for r in by[h]) for t in FIELDS}
            for k, by in results.items()
        }
        report[h] = {
            "totals": cells,
            "effects": {
                t: effects([[r[t] for r in by[h]] for by in results.values()])
                for t in FIELDS
            },
        }
    OUT.write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
