"""Grow training-only late prefixes from our own random-initialized lineages."""

import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g53_screen import execute
from g86_bank import BANK, read
from g95_play import settings, stamp
from v8_collect import digest

BASE = Path("runs/g96")
CACHE = BASE / "reach.jsonl"
COUNT = 64
ATTEMPTS = 96
TEACHER = "practice"


def rank(r):
    return (r["won"], r["gates"][-1][1], r["gates"][-1][2])


def roots():
    rows = read()
    groups = []
    for h in HEROES:
        pool = [
            r
            for r in rows
            if r["hero"] == h and not r["cap"] and r["gates"][-1][1] >= 2
        ]
        pool.sort(key=rank, reverse=True)
        groups.append(pool[:COUNT])
    tasks = [r for pair in zip(*groups, strict=True) for r in pair]
    if len({r["opening"] for r in tasks}) != COUNT * len(HEROES):
        raise ValueError("not enough starts")
    return tasks


def cutoff(row, i, rng):
    """Vary the point of departure from a real path. No identity or HP tests."""
    fights = [j for j, act, _, f, _ in row["gates"] if f is not None and act >= 2]
    if not fights:
        raise ValueError("no Act 2 combat")
    d = (1, 2, 1, 3, 2, 4, 1, 6)[i % 8]
    at = fights[-min(d, len(fights))]
    actions = row["actions"]
    if i % 8 == 2:
        options = [
            j
            for j in range(at, len(actions))
            if actions[j][0] in (1, 2) and actions[j][2] > 1
        ]
        return rng.choice(options) if options else at
    if i % 8 in (1, 3, 5, 7):
        return next(
            (
                j
                for j in reversed(range(at))
                if actions[j][0] in (9, 10, 15) and actions[j][2] > 1
            ),
            at,
        )
    return at


def collect(task):
    index, r = task
    h, s = r["hero"], r["opening"]
    rng = Random(s + 9612)
    bank = [r]
    history = []
    for i in range(ATTEMPTS):
        if bank[0]["won"]:
            break
        parent = bank[0] if i % 3 == 0 else rng.choice(bank[:4])
        j = cutoff(parent, i, rng)
        cut = parent["actions"][:j]
        c, e = settings(TEACHER, h, s, False)
        t = (0.3, 0.6, 1.0)[i % 3]
        e.update(
            SPIRE_PREFIX62=encode(cut),
            SPIRE_TRAIL54="1",
            SPIRE_STREAM=str(96000000 + 100 * index + i),
            SPIRE_FAMILIES60=f"{t},1,1",
        )
        g = json.loads(execute(c, e).stdout)
        if (
            g["practice"]
            or g["retry"]
            or g["restart62"] != j
            or g["trace54"][:j] != cut
            or g["end"] != len(g["trace54"])
            or ("cap" in g and g["cap"][0] != "turns")
        ):
            raise ValueError("prefix mismatch")
        item = {"actions": g["trace54"], "gates": g["gates54"], "won": int(g["won"])}
        history.append([j, g["floor"], int(g["won"]), int("cap" in g)])
        if (
            "cap" not in g
            and rank(item)[1] >= 2
            and all(item["actions"] != x["actions"] for x in bank)
        ):
            bank.append(item)
            rng.shuffle(bank)
            bank = sorted(bank, key=rank, reverse=True)[:6]
    best = bank[0]
    return {
        "opening": s,
        "hero": h,
        "initial": rank(r),
        "history": history,
        "best": {k: best[k] for k in ("actions", "gates", "won")},
    }


def header():
    return {
        "source": digest(Path(__file__)),
        "bank": digest(BANK),
        "actor": stamp(TEACHER),
    }


def run(n=0):
    jobs = roots()
    meta = header()
    tmp = CACHE.with_suffix(".part")
    p = CACHE if CACHE.exists() else tmp
    rows = []
    if p.exists():
        with p.open() as src:
            recorded = json.loads(next(src))
            # The initial collector compared an in-memory tuple against a JSON
            # list only after flushing every record. Its fresh read passed.
            # Allow that exact completed archive only, never a mixed resume.
            old = "451b573a688f9d2eac3836335049a93428ab5de998b407504379201ccb2fe8a0"
            if (
                p == CACHE
                and digest(p)
                == "8ce28f01edadcf223e4f19d1c4d91d6405101aac3f24362523e01c25383b4298"
                and recorded.get("source") == old
            ):
                recorded["source"] = meta["source"]
            if recorded != meta:
                raise ValueError("different rollout inputs")
            rows = list(map(json.loads, src))
    if n and not CACHE.exists():
        BASE.mkdir(exist_ok=True, parents=True)
        with ProcessPoolExecutor(n) as pool, tmp.open("a") as out:
            if not out.tell():
                print(encode(meta), file=out, flush=True)
            for row in pool.map(collect, list(enumerate(jobs))[len(rows) :]):
                rows.append(row)
                print(encode(row), file=out, flush=True)
                print(
                    len(rows),
                    row["hero"],
                    rank(row["best"]),
                    len(row["history"]),
                    flush=True,
                )
    for r, x in zip(rows, jobs, strict=True):
        if (
            (r["hero"], r["opening"]) != (x["hero"], x["opening"])
            or rank(r["best"]) < rank(x)
            or list(rank(x)) != list(r["initial"])
        ):
            raise ValueError("invalid frontier")
    if n and not CACHE.exists():
        tmp.replace(CACHE)
    return rows


if __name__ == "__main__":
    rows = run(int(sys.argv[1]))
    print(Counter((r["hero"], rank(r["best"])[1], r["best"]["won"]) for r in rows))
