"""Training-only self-play with saved prefixes. Reserve independent transfer positions."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g53_screen import execute
from g101_screen import switch
from g104_play import settings, stamp
from v8_collect import digest

BASE = Path("runs/g105")
INDEX = BASE / "bank.jsonl"
FIRST = 257010000
SIZE = 48
TRAIN = 36
LIMIT = 64
TEST = [s + i for s in (258100000, 258300000, 258500000, 258700000) for i in range(250)]


def jobs():
    return [(h, FIRST + 2 * i + j) for i in range(SIZE) for j, h in enumerate(HEROES)]


def train(s):
    if not FIRST <= s < FIRST + SIZE * 2:
        raise ValueError("unregistered start")
    return s < FIRST + TRAIN * 2


def attempt(h, s, i, cut):
    c, e = settings("practice", h, s, False)
    stream = 105000000 + 256 * (s - FIRST) + i
    if i % 4 != 2:
        switch(e, 35, 1001)
    t = (0.30, 0.55, 0.30, 1.0)[i % 4]
    e.update(
        SPIRE_FAMILIES60=f"{t},1,1",
        SPIRE_STREAM=str(stream),
        SPIRE_TRAIL54="1",
        SPIRE_PREFIX62=encode(cut),
    )
    g = json.loads(execute(c, e).stdout)
    a = g["trace54"]
    if (
        g["practice"]
        or g["retry"]
        or g["restart62"] != len(cut)
        or a[: len(cut)] != cut
        or len(a) != g["end"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid prefix or trajectory")
    fs = list(g["bosses"].values())
    return {
        "actions": a,
        "gates": g["gates54"],
        "won": int(g["won"]),
        "floor": g["floor"],
        "clears": sum(int(b["cleared"]) for b in fs),
        "acts": sum(b["room"] == "boss" and b["cleared"] for b in fs),
        "cap": int("cap" in g),
        "stream": stream,
        "at": len(cut),
    }


def rank(r):
    return (r["won"], r["acts"], r["floor"], r["clears"])


def reset(r, i, rng):
    if i % 13 == 0 and r["acts"] < 2:
        return []
    gates = [q for q, _, _, _, room in r["gates"] if room]
    if not gates:
        return []
    a = r["actions"]
    j = gates[-min(len(gates), rng.choice((1, 1, 1, 2, 3, 5)))]
    if i % 5 in (0, 1):
        j = next(
            (p for p in reversed(range(j)) if a[p][0] in (9, 10, 15) and a[p][2] > 1), j
        )
    if i % 5 == 2:
        j = gates[-1]
        if j < len(a):
            j = rng.randrange(j, len(a))
    return a[:j]


def extend(job):
    h, s = job
    rng = Random(s)
    paths = []
    history = []
    for i in range(LIMIT):
        cut = (
            reset(paths[0 if i % 3 else rng.randrange(len(paths))], i, rng)
            if paths
            else []
        )
        r = attempt(h, s, i, cut)
        history.append([r[k] for k in ("at", "acts", "floor", "cap", "won")])
        if not r["cap"] and all(p["actions"] != r["actions"] for p in paths):
            paths.append(r)
            rng.shuffle(paths)
            paths = sorted(paths, key=rank, reverse=True)[:4]
        if r["won"]:
            break
    return {"hero": h, "opening": s, "history": history, "best": paths[0]}


def read(n=0):
    spec = {
        "code": digest(Path(__file__)),
        "protocol": digest(Path("GRAPH105_PLAN.md")),
        "actor": stamp("practice"),
    }
    tmp = INDEX.with_suffix(".partial")
    f = INDEX if INDEX.exists() else tmp
    rows = []
    if f.exists():
        with f.open() as fp:
            if json.loads(next(fp)) != spec:
                raise ValueError("bank drift")
            rows = list(map(json.loads, fp))
    if [(r["hero"], r["opening"]) for r in rows] != jobs()[: len(rows)] or set(
        TEST
    ).intersection(s for _, s in jobs()):
        raise ValueError("bank selection")
    if not INDEX.exists() and n:
        with ThreadPoolExecutor(n) as pool, tmp.open("a") as out:
            if not out.tell():
                print(encode(spec), file=out)
            for r in pool.map(extend, jobs()[len(rows) :]):
                rows.append(r)
                print(encode(r), file=out, flush=True)
                if len(rows) % 4 == 0:
                    print(
                        len(rows),
                        [
                            [
                                sum(
                                    x["best"]["acts"] >= a and x["hero"] == h
                                    for x in rows
                                )
                                for a in range(1, 5)
                            ]
                            for h in HEROES
                        ],
                        flush=True,
                    )
        tmp.replace(INDEX)
    if len(rows) != len(jobs()) or not INDEX.exists():
        raise ValueError("incomplete bank")
    return rows


if __name__ == "__main__":
    read(int(sys.argv[1]))
