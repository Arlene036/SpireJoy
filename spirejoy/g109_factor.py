"""Exploratory inference-only factorial. Separate combat temperature from potion search cost."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g101_screen import switch
from g109_eval import file, read
from g109_play import BASE, TEST, settings, stamp
from joyrm.scratch27 import evaluate as brief
from joyrm.settled30 import evaluate
from v8_collect import digest

FIELDS = ("act1", "act2", "won", "joy_win", "complete_j", "floor", "cap")
KEYS = ("control", "cool", "cost", "stock")


def play(task):
    h, s, k = task
    c, e = settings("control", h, s, False)
    if k == "cool":
        e["SPIRE_FAMILIES60"] = "0.30,1,1"
    elif k == "cost":
        switch(e, 35, 1001)
    else:
        raise ValueError("unexpected crossing")
    g = json.loads(execute(c, e).stdout)
    if (
        g["restart62"]
        or g["practice"]
        or g["retry"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("not natural")
    a = brief(g)["acts"]
    j = evaluate(g, full=True)["joy"]
    return [
        h,
        s,
        k,
        int(a >= 1),
        int(a == 2),
        int(g["won"]),
        int(g["won"] and j >= 0.70),
        j,
        g["floor"],
        int("cap" in g),
    ]


def validate():
    for h in HEROES:
        c, e = settings("control", h, 0, False)
        d, f = settings("stock", h, 0, False)
        switch(e, 35, 1001)
        e["SPIRE_FAMILIES60"] = "0.30,1,1"
        if c != d or f != e:
            raise ValueError("unmatched stock policy")


def cross(x):
    a, b, c, d = [x[k] for k in KEYS]
    if any(v.shape != a.shape for v in (b, c, d)):
        raise ValueError("unpaired data")
    return {
        "cool-control": b - a,
        "cost-control": c - a,
        "stock-cool": d - b,
        "stock-cost": d - c,
        "interaction": d - b - c + a,
    }


def main(n):
    validate()
    baselines = {k: read(k) for k in ("control", "stock")}
    header = {
        "files": {k: digest(file(k)) for k in baselines},
        "actors": {k: stamp(k) for k in baselines},
        "source": digest(Path(__file__)),
    }
    p = BASE / "factor.jsonl"
    jobs = [[h, s, k] for s in TEST for h in HEROES for k in ("cool", "cost")]
    if not p.exists():
        p.write_text(encode(header) + "\n")
    sig, *data = map(json.loads, p.read_text().splitlines())
    if header != sig or [r[:3] for r in data] != jobs[: len(data)]:
        raise ValueError("changed factorial")
    with p.open("a") as f, ThreadPoolExecutor(n) as pool:
        for r in pool.map(play, jobs[len(data) :]):
            if r[-1] and play(r[:3]) != r:
                raise ValueError("unstable cap")
            print(encode(r), file=f, flush=True)
            data.append(r)
            if len(data) % 500 == 0:
                print(len(data), flush=True)
    out = {**header, "archive": digest(p)}
    for h in HEROES:
        x = {
            k: np.array(
                [
                    [
                        r[t]
                        if t != "joy_win"
                        else int(r["won"] and r["complete_j"] >= 0.70)
                        for t in FIELDS
                    ]
                    for r in q[h]
                ],
                float,
            )
            for k, q in baselines.items()
        }
        for k in ("cool", "cost"):
            rows = [r for r in data if r[0] == h and r[2] == k]
            if [r[1] for r in rows] != TEST:
                raise ValueError("missing start")
            x[k] = np.array([r[3:] for r in rows], float)
        out[h] = {
            "sums": {
                k: dict(zip(FIELDS, v.sum(0).tolist(), strict=True))
                for k, v in x.items()
            },
            "changes": {
                k: {f: paired(vals) for f, vals in zip(FIELDS, v.T, strict=True)}
                for k, v in cross(x).items()
            },
        }
        print(h, [x[k].sum(0)[:4] for k in KEYS])
    Path("results/graph109-factor.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
