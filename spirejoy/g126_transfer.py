"""Paired continuation test. Cluster both search samples by original opening."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g65_panel import paired
from g126_collect import SOURCES, entries, rollout
from g126_play import NEW, settings, stamp
from joyrm.frontier126 import evaluate
from v8_collect import digest

ARMS = ("parent", *NEW)
STREAMS = (126200001, 126200002)
OUT = Path("results/graph126-transfer.json")


def run(job):
    t, u, k = job
    g = rollout(t, u, settings, k)
    if "cap" in g:
        return None
    q = evaluate(g["bosses"], t["first"], g["won"])
    q["act3"] = int(g["bosses"][str(len(g["bosses"]) - 1)]["act"] == 3)
    return q


def summarize(data):
    complete = [x for x in data if all(v is not None for v in x.values())]
    if not complete:
        raise ValueError("empty holdout")
    keys = next(iter(complete[0].values())).keys()
    means = {
        k: {
            name: [fmean(row[u, k][name] for u in STREAMS) for row in complete]
            for name in keys
        }
        for k in ARMS
    }
    return {
        "starts": len(data),
        "matched": len(complete),
        "values": {
            k: {name: fmean(y) for name, y in group.items()}
            for k, group in means.items()
        },
        "paired": {
            a + "-" + b: {
                name: paired(
                    [i - j for i, j in zip(means[a][name], means[b][name], strict=True)]
                )
                for name in keys
            }
            for a, b in (
                ("joint", "parent"),
                ("survival", "parent"),
                ("joint", "survival"),
            )
        },
    }


def source():
    return {
        str(p): digest(p)
        for p in (
            Path(__file__),
            Path("joyrm/frontier126.py"),
            Path("g126_collect.py"),
            *(s.file("hold") for s in SOURCES),
        )
    }


def main(n):
    ts = entries("hold")
    old = source()
    policies = {k: stamp(k) for k in ARMS}
    jobs = [(t, u, k) for t in ts for u in STREAMS for k in ARMS]
    grouped = [{} for t in ts]
    with ProcessPoolExecutor(n) as pool:
        for j, (q, (_, u, k)) in enumerate(zip(pool.map(run, jobs), jobs, strict=True)):
            grouped[j // (len(ARMS) * len(STREAMS))][u, k] = q
            if j % 200 == 0:
                print(j, len(jobs), flush=True)
    if old != source() or policies != {k: stamp(k) for k in ARMS}:
        raise ValueError("changed holdout")
    out = {"source": old, "policies": policies, "streams": STREAMS}
    for h in HEROES:
        out[h] = {
            part: summarize(
                [
                    row
                    for t, row in zip(ts, grouped, strict=True)
                    if t["hero"] == h and (t["room"] == "boss") == boss
                ]
            )
            for part, boss in (("boss", True), ("middle", False))
        }
    OUT.write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
