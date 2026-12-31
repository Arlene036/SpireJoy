"""Seek reachable training finishes. No retries or selection in the evaluation panel."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import encode
from g53_screen import execute
from g81_reach import OUT
from g81_reach import read as prior
from g101_screen import switch
from g104_play import settings, stamp
from g105_bank import BASE, INDEX, TEST, read, train
from v8_collect import digest

BUDGET = 96


def inputs(source):
    if source == "legacy":
        rows = prior()
    elif source == "new":
        rows = [r for r in read() if train(r["opening"])]
    else:
        raise ValueError(source)
    return [r for r in rows if r["best"]["acts"] >= 2 and not r["best"]["cap"]]


def start(r, i, rng):
    a = r["actions"]
    gates = [t for t, _, _, _, room in r["gates"] if room]
    m = gates[-1]
    # Back up to a previous fight or a preceding draft to escape unsalvageable states.
    if i % 6 < 2:
        m = gates[-min(len(gates), rng.choice((2, 2, 3, 4)))]
        if i % 6 == 0:
            m = next(
                (t for t in reversed(range(m)) if a[t][0] == 10 and a[t][2] > 1), m
            )
    elif i % 6 > 2 and m < len(a):
        m = rng.randrange(m, len(a))
    return a[:m]


def explore(job):
    source, j, row = job
    h, s = row["hero"], row["opening"]
    rng = Random(105000 + s)
    b = row["best"]
    paths = [(b["won"], b["acts"], b["floor"], 0, b)]
    hist = []
    for i in range(BUDGET):
        if paths[0][0]:
            break
        p = paths[0 if i % 2 else rng.randrange(len(paths))][-1]
        cut = start(p, i, rng)
        c, e = settings("practice", h, s, False)
        if i % 3:
            switch(e, 35, 1001)
        stream = 105500000 + (100000 if source == "new" else 0) + j * 100 + i
        e.update(
            SPIRE_TRAIL54="1",
            SPIRE_PREFIX62=encode(cut),
            SPIRE_STREAM=str(stream),
            SPIRE_FAMILIES60=f"{rng.choice((0.30, 0.5, 1.0))},1,1",
        )
        g = json.loads(execute(c, e).stdout)
        a = g["trace54"]
        if (
            a[: len(cut)] != cut
            or g["restart62"] != len(cut)
            or g["retry"]
            or g["practice"]
            or len(a) != g["end"]
        ):
            raise ValueError("bad replay")
        fs = [g["bosses"][str(m)] for m in range(len(g["bosses"]))]
        wins = sum(f["room"] == "boss" and bool(f["cleared"]) for f in fs)
        # Tie-break within a floor using effective outgoing damage only, never player health.
        dmg = sum(
            max(0, d[2] - d[3]) for _, (*_, d) in fs[-1]["events"] if d[0] == "hit"
        )
        hist.append([len(cut), wins, g["floor"], int("cap" in g), int(g["won"])])
        if "cap" in g or any(v[-1]["actions"] == a for v in paths):
            continue
        r = {
            "actions": a,
            "gates": g["gates54"],
            "won": int(g["won"]),
            "acts": wins,
            "floor": g["floor"],
            "cap": 0,
        }
        paths.append((r["won"], wins, g["floor"], dmg, r))
        rng.shuffle(paths)
        paths = sorted(paths, key=lambda x: x[:4], reverse=True)[:4]
    return {"hero": h, "opening": s, "history": hist, "best": paths[0][-1]}


def path(source):
    return BASE / ("extend_" + source + ".jsonl")


def group(source, workers=0):
    src = inputs(source)
    dest = path(source)
    tmp = dest.with_suffix(".partial")
    p = dest if dest.exists() else tmp
    spec = {
        "actor": stamp("practice"),
        "code": digest(Path(__file__)),
        "input": digest(OUT if source == "legacy" else INDEX),
        "origin": source,
        "bank": digest(Path("g105_bank.py")),
    }
    rows = []
    if p.exists():
        with p.open() as f:
            if json.loads(next(f)) != spec:
                raise ValueError("changed input")
            rows = list(map(json.loads, f))
    if not dest.exists() and workers:
        with ThreadPoolExecutor(workers) as pool, tmp.open("a") as f:
            if not f.tell():
                print(encode(spec), file=f, flush=True)
            jobs = [(source, j, r) for j, r in enumerate(src) if j >= len(rows)]
            for r in pool.map(explore, jobs):
                rows.append(r)
                print(encode(r), file=f, flush=True)
                print(
                    len(rows),
                    r["hero"],
                    r["best"]["acts"],
                    r["best"]["floor"],
                    flush=True,
                )
        tmp.replace(dest)
    if not dest.exists():
        raise ValueError("incomplete extension")
    for x, y in zip(src, rows, strict=True):
        if (
            (x["hero"], x["opening"]) != (y["hero"], y["opening"])
            or y["opening"] in TEST
            or y["best"]["acts"] < x["best"]["acts"]
        ):
            raise ValueError("changed restart")
    return rows


if __name__ == "__main__":
    group(sys.argv[1], int(sys.argv[2]))
