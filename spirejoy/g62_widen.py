"""Equal exploration allowance per hero to reach the last fight from Act 3."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g61_stages import FOLDERS
from g62_expand import BASE, begin, bosses, read, setup
from g62_front import FRONT, roots, sample, signature
from v8_collect import digest

WIDE = BASE / "wide.jsonl"
LAST = BASE / "last.jsonl"
N = 756


def hashes():
    return {**signature(), "prior": digest(FRONT), "code": digest(Path(__file__))}


def tasks(data):
    bank = {h: [r for r in data if r["hero"] == h and r["act"] == 3] for h in HEROES}
    for i in range(N):
        for h in HEROES:
            r = bank[h][i % len(bank[h])]
            yield h, r["opening"], r["actions"][: begin(r, 3)], 1000 + i


def roll(task):
    h, s, seq, u = task
    mode = ("unit", "fight", "route", "all", "high")[u % 5]
    c, e = setup(FOLDERS["strict"], h, s, u, mode, seq)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if (
        g["trace54"][: len(seq)] != seq
        or g["practice"]
        or g["retry"]
        or g["restart62"] != len(seq)
        or g["end"] != len(g["trace54"])
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("incorrect suffix")
    r = {
        "hero": h,
        "opening": s,
        "mode": mode,
        "stream": u,
        "gates": g["gates54"],
        "cap": int("cap" in g),
        "won": int(g["won"]),
    }
    r["actions"] = g["trace54"] if bosses(r) else []
    return r


def late(data):
    for h, s, seq in roots(data):
        for u in range(2001, 2033):
            yield h, s, seq, u


def collect(dest, jobs, op, n):
    src = hashes()
    if dest == LAST:
        src["first"] = digest(WIDE)
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        with ThreadPoolExecutor(n) as pool, tmp.open("x") as f:
            print(encode(src), file=f)
            b = w = 0
            for i, r in enumerate(pool.map(op, jobs), 1):
                print(encode(r), file=f)
                w += r["won"]
                b += int("gates" in r and len(bosses(r)) == 2)
                if i % 128 == 0:
                    print(dest, i, b, w, flush=True)
        tmp.replace(dest)
    with dest.open() as f:
        if json.loads(next(f)) != src:
            raise ValueError("changed procedure")
        rows = list(map(json.loads, f))
    for row, (h, s, seq, u) in zip(rows, jobs, strict=True):
        if (row["hero"], row["opening"], row["stream"]) != (h, s, u) or (
            row["actions"] and row["actions"][: len(seq)] != seq
        ):
            raise ValueError("wrong schedule")
    return rows


def data(n=0):
    if n == 0 and (not WIDE.exists() or not LAST.exists()):
        raise ValueError("incomplete")
    wide = collect(WIDE, list(tasks(read())), roll, n)
    final = collect(LAST, list(late(wide)), sample, n)
    return wide, final


if __name__ == "__main__":
    for rows in data(int(sys.argv[1])):
        for h in HEROES:
            a = [x for x in rows if x["hero"] == h]
            print(
                h,
                len(a),
                sum(x["won"] for x in a),
                len({x["opening"] for x in a if x["won"]}),
            )
