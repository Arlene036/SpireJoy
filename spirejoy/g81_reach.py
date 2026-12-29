"""Extend a fixed number of late self-play frontiers. No test or human prefixes."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

from g26_eval import HEROES, encode
from g81_bank import BANK, BASE, FIRST, build, rank, sample
from v8_collect import digest

OUT = BASE / "late.jsonl"
EXTRA = 96
ROOTS = 12


def extend(path):
    hero, s = path["hero"], path["opening"]
    rng = Random(811 + s)
    bank = [path["best"]]
    history = []
    for i in range(EXTRA):
        if bank[0]["won"]:
            break
        parent = rng.choice(bank[:3])
        gates = [j for j, *_, room in parent["gates"] if room]
        start = gates[-1]
        actions = parent["actions"]
        if i % 4 == 0:
            j = start + rng.randrange(0, max(1, len(actions) - start))
        else:
            u = rng.choice((1, 1, 2, 2, 3, 4, 6))
            j = gates[max(0, len(gates) - u)]
            if i % 4 != 1:
                j = next(
                    (
                        t
                        for t in reversed(range(j))
                        if actions[t][0] in (9, 10, 15) and actions[t][2] > 1
                    ),
                    j,
                )
        r = sample(
            hero,
            s,
            82000000 + 100 * (s - FIRST) + i,
            actions[:j],
            (0.3, 0.5, 0.7)[i % 3],
        )
        history.append([r[k] for k in ("restart", "floor", "acts", "won", "cap")])
        if all(x["actions"] != r["actions"] for x in bank):
            bank.append(r)
            rng.shuffle(bank)
            bank = sorted(bank, key=rank, reverse=True)[:5]
    return {"hero": hero, "opening": s, "best": bank[0], "history": history}


def read(n=0):
    bank = build()
    jobs = [
        x
        for h in HEROES
        for x in sorted(
            (v for v in bank if v["hero"] == h),
            key=lambda z: rank(z["best"]),
            reverse=True,
        )[:ROOTS]
    ]
    header = {"bank": digest(BANK), "code": digest(Path(__file__))}
    tmp = OUT.with_suffix(".part")
    f = OUT if OUT.exists() else tmp
    done = []
    if f.exists():
        with f.open() as src:
            if json.loads(next(src)) != header:
                raise ValueError("bank changed")
            done = list(map(json.loads, src))
    if not OUT.exists():
        with ThreadPoolExecutor(n) as pool, tmp.open("a") as out:
            if not out.tell():
                print(encode(header), file=out)
            for row in pool.map(extend, jobs[len(done) :]):
                done.append(row)
                print(encode(row), file=out, flush=True)
                print(row["hero"], row["opening"], rank(row["best"]), flush=True)
        tmp.replace(OUT)
    index = {}
    for row, base in zip(done, jobs, strict=True):
        if row["opening"] != base["opening"] or rank(row["best"]) < rank(base["best"]):
            raise ValueError("bad extension")
        index[row["opening"]] = row
    return [
        dict(
            row,
            best=index[row["opening"]]["best"],
            extra=index[row["opening"]]["history"],
        )
        if row["opening"] in index
        else dict(row, extra=[])
        for row in bank
    ]


if __name__ == "__main__":
    read(int(sys.argv[1]))
