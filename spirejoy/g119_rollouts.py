"""Closed-loop check on held Act 2 starts. Fresh paired streams clustered by opening."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g117_encounters import run
from g118_bank import FIELDS, score
from g119_entries import BASE, file, load
from g119_play import NEW, settings, stamp
from v8_collect import digest

OUT = Path("results/graph119-rollouts.json")
ACTORS = ("parent", *NEW)
STREAMS = (119020000, 119030000, 119040000)
NAMES = (
    "initial",
    "three",
    "stage",
    "won",
    "clears",
    "local",
    "J",
    "peak",
    "links",
    "flow",
    "reuse",
    "picks",
    "skip",
)


def one(task):
    r, k, s = task
    g = run(r, s, mode=k, actor=settings)
    i = r["first"]
    games = list(g["bosses"].values())
    v = dict(zip(FIELDS, score(g, i, 2, len(r["cut"]) - 1), strict=True))
    v["initial"] = int(g["bosses"][str(i)]["cleared"])
    v["clears"] = sum(b["cleared"] for b in games if b["act"] == 2)
    return [int("cap" in g), *[v[x] for x in NAMES]]


def source():
    return {
        "actors": {k: stamp(k)["source"] for k in ACTORS},
        "starts": digest(file("hold")),
        "streams": list(STREAMS),
        "files": {
            f: digest(Path(f))
            for f in (
                "g119_rollouts.py",
                "g117_encounters.py",
                "g118_bank.py",
                "g119_play.py",
            )
        },
    }


def tasks():
    return [(t, k, s) for t in load("hold") for k in ACTORS for s in STREAMS]


def report():
    path = BASE / "conditional.jsonl"
    with path.open() as f:
        signature = json.loads(next(f))
        if signature != source():
            raise ValueError("inputs changed")
        data = []
        for (t, k, s), line in zip(tasks(), f, strict=True):
            *key, v = json.loads(line)
            if key != [t["hero"], t["opening"], k, s]:
                raise ValueError("reordered runs")
            data.append(v)
    result = {"records": digest(path), "sources": signature}
    entries = load("hold")
    raw = np.array(data).reshape(
        len(entries), len(ACTORS), len(STREAMS), 1 + len(NAMES)
    )
    for h in HEROES:
        group = raw[[t["hero"] == h for t in entries]]
        keep = group[:, :, :, 0].max((1, 2)) == 0
        a = group[keep, :, :, 1:]
        d = {"all": len(group), "matched": len(a), "removed": int(sum(~keep))}
        for j, k in enumerate(ACTORS):
            q = a[:, j]
            delta = (q - a[:, 0]).mean(1)
            d[k] = {
                "runs": len(a) * len(STREAMS),
                "sums": dict(zip(NAMES, q.sum((0, 1)).tolist(), strict=True)),
                "paired": {n: paired(delta[:, i]) for i, n in enumerate(NAMES)},
            }
        result[h] = d
    return result


if __name__ == "__main__":
    path = BASE / "conditional.jsonl"
    if not path.exists():
        with path.open("x") as f, ProcessPoolExecutor(int(sys.argv[1])) as pool:
            print(encode(source()), file=f)
            jobs = tasks()
            for i, ((t, k, s), v) in enumerate(
                zip(jobs, pool.map(one, jobs), strict=True), 1
            ):
                print(encode([t["hero"], t["opening"], k, s, v]), file=f)
                if i % 200 == 0:
                    print(i, flush=True)
    OUT.write_text(encode(report()) + "\n")
