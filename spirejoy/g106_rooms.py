"""Held-out combat entrances. Extend only the first 32 naturally reached Act 2 starts per hero."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g53_screen import execute
from g104_rooms import opening
from g106_bank import BASE, HOLD, manifest, teacher
from v8_collect import digest

N = 32
LIMIT = 32
INDEX = BASE / "entrances.jsonl"


def play(h, s, stream, cut):
    c, e = teacher(h, s, stream, cut)
    g = json.loads(execute(c, e).stdout)
    if (
        g["trace54"][: len(cut)] != cut
        or g["restart62"] != len(cut)
        or g["retry"]
        or g["practice"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("invalid start")
    return g


def marker(b):
    from hashlib import sha256

    return sha256(encode(opening(b)).encode()).hexdigest()


def extend(q):
    num, m = q
    h, s = m["hero"], m["opening"]
    rng = Random(106000 + s)
    g = play(h, s, m["stream"], [])
    if g["end"] != m["steps"] or bool(g["won"]) != bool(m["won"]):
        raise ValueError("teacher mismatch")
    points = {}
    best = None
    for i in range(LIMIT + 1):
        if i:
            _, a, starts = best
            t = rng.choice(starts[-min(len(starts), rng.choice((1, 2, 3, 6, 10))) :])
            g = play(h, s, 106700000 + num * 100 + i, a[:t])
        if "cap" in g:
            continue
        a = g["trace54"]
        starts = []
        for t, act, _, idx, room in g["gates54"]:
            if act != 2:
                continue
            starts.append(t)
            if room not in ("elite", "boss") or room in points:
                continue
            b = g["bosses"][str(idx)]
            if b["act"] != 2 or b["room"] != room:
                raise ValueError("room mismatch")
            if b["zones"]:
                points[room] = [idx, a[:t], marker(b), i]
        if "boss" in points:
            break
        if not starts:
            raise ValueError("lost Act 2")
        rank = (
            g["floor"],
            sum(b["cleared"] for b in g["bosses"].values()),
            rng.random(),
        )
        if not best or rank > best[0]:
            best = (rank, a, starts)
    return {"hero": h, "opening": s, "tries": i, "points": points}


def entrances(n=0):
    meta = {
        "inputs": digest(HOLD),
        "method": digest(Path(__file__)),
        "snapshots": digest(Path("g104_rooms.py")),
    }
    valid = manifest(True)
    tasks = [
        m
        for h in HEROES
        for m in [
            r for r in valid if r["hero"] == h and r["acts"] >= 2 and not r["cap"]
        ][:N]
    ]
    if len(tasks) != N * 2:
        raise ValueError("insufficient independent starts")
    if not INDEX.exists() and n:
        tmp = INDEX.with_suffix(".partial")
        if not tmp.exists():
            tmp.write_text(encode(meta) + "\n")
        lines = tmp.read_text().splitlines()
        if json.loads(lines[0]) != meta:
            raise ValueError("changed input")
        with tmp.open("a") as f, ThreadPoolExecutor(n) as pool:
            for j, t in enumerate(
                pool.map(extend, list(enumerate(tasks))[len(lines) - 1 :]), len(lines)
            ):
                print(encode(t), file=f, flush=True)
                print(j, t["hero"], t["tries"], list(t["points"]), flush=True)
        tmp.replace(INDEX)
    head, *cases = map(json.loads, INDEX.read_text().splitlines())
    if head != meta or any(
        (r["hero"], r["opening"]) != (m["hero"], m["opening"])
        for r, m in zip(cases, tasks, strict=True)
    ):
        raise ValueError("different teacher")
    return cases


if __name__ == "__main__":
    entrances(int(sys.argv[1]))
