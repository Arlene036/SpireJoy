"""Exploratory intervention on exported towers. Reuse no states across policies."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g65_panel import paired
from g67_eval import replay
from g81_eval import file, read
from g81_play import ARMS, BASE, TEST, settings, stamp
from v8_collect import digest

CROSS = {"build": ("strict", "base"), "combat": ("base", "strict")}
MODELS = {k: ARMS[a] for k, (a, _) in CROSS.items()}
FIELDS = ("act1", "act2", "won", "complete_j", "floor", "skip_fraction", "cap")


def hybrid(key, h, s):
    a, b = CROSS[key]
    c, e = settings(a, h, s)
    d, f = settings(b, h, s)
    if c[0] != d[0] or c[3:-1] != d[3:-1] or c[1] != c[-1] or d[1] != d[-1]:
        raise ValueError("non-tower change")
    if digest(Path(e["SPIRE_RELATION"])) != digest(Path(f["SPIRE_RELATION"])) or {
        k: v for k, v in e.items() if k.startswith("SPIRE_") and k != "SPIRE_RELATION"
    } != {
        k: v for k, v in f.items() if k.startswith("SPIRE_") and k != "SPIRE_RELATION"
    }:
        raise ValueError("unmatched graph or temperature")
    c[2] = d[2]
    return c, e


def eval_one(job):
    r = replay(job, hybrid, MODELS)
    if r["cap"] and r != replay(job, hybrid, MODELS):
        raise ValueError("unverified cap")
    return [r["hero"], r["opening"], *[r[k] for k in FIELDS]]


def matrix(data):
    if [r[1] for r in data] != TEST:
        raise ValueError("unpaired starts")
    return np.array([r[2:] for r in data], float)


def summarize(data):
    contrasts = {
        "build_pre_combat": data["build"] - data["base"],
        "combat_pre_build": data["combat"] - data["base"],
        "build_joint_combat": data["strict"] - data["combat"],
        "combat_joint_build": data["strict"] - data["build"],
        "interaction": data["strict"] - data["combat"] - data["build"] + data["base"],
    }
    return {
        "means": {
            k: dict(zip(FIELDS, v.mean(0).tolist(), strict=True))
            for k, v in data.items()
        },
        "paired": {
            k: {t: paired(v[:, i]) for i, t in enumerate(FIELDS)}
            for k, v in contrasts.items()
        },
    }


def main(workers):
    control = {k: stamp(k) for k in ("base", "strict")}
    src = {"policies": control, "code": digest(Path(__file__))}
    p = BASE / "swap.jsonl"
    jobs = [(k, h, s) for k in CROSS for s in TEST for h in HEROES]
    rows = []
    if p.exists():
        with p.open() as f:
            if json.loads(next(f)) != src:
                raise ValueError("source drift")
            rows = list(map(json.loads, f))
    with p.open("a") as dest, ProcessPoolExecutor(workers) as pool:
        if not dest.tell():
            print(encode(src), file=dest)
        for row in pool.map(eval_one, jobs[len(rows) :]):
            print(encode(row), file=dest, flush=True)
            rows.append(row)
            if len(rows) % 500 == 0:
                print(len(rows), flush=True)
    controls = {k: read(k) for k in control}
    by = {}
    for h in HEROES:
        data = {
            k: matrix([[h, r["opening"], *[r[t] for t in FIELDS]] for r in v[h]])
            for k, v in controls.items()
        }
        for k in CROSS:
            data[k] = matrix(
                [
                    r
                    for (a, b, s), r in zip(jobs, rows, strict=True)
                    if (a, b) == (k, h) and r[:2] == [b, s]
                ]
            )
        by[h] = summarize(data)
    out = {
        **src,
        "controls": {k: digest(file(k)) for k in control},
        "records": digest(p),
        "heroes": by,
    }
    Path("results/graph81-swap.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
