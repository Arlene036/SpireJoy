"""Search the training bank only. Record each attempt and verify its restart."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g62_front import original, roots
from g62_widen import data as old
from g63_front import data
from g65_play import configured
from g65_policy import path
from g66_play import BASE, TEST
from v8_collect import digest

FILE = BASE / "newbank.jsonl"


def starts():
    extra, _ = old()
    second, third, _ = data()
    return list(roots(original() + extra + second + third))


def run(item):
    h, s, seq, i = item
    k = ("full", "mixed", "win")[i // 4]
    mode = ("unit", "fight")[i % 2]
    horizon = ("one", "two")[i // 2 % 2]
    c, e = configured(path(k), h, s, 6600100 + i, horizon, mode)
    e.update(SPIRE_TRAIL54="1", SPIRE_PREFIX62=encode(seq))
    g = json.loads(execute(c, e).stdout)
    if (
        s in TEST
        or g["trace54"][: len(seq)] != seq
        or g["restart62"] != len(seq)
        or g["retry"]
        or g["practice"]
        or g["end"] != len(g["trace54"])
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("bad replay")
    return {
        "hero": h,
        "opening": s,
        "start": len(seq),
        "variant": i,
        "won": int(g["won"]),
        "cap": int("cap" in g),
        "actions": g["trace54"] if g["won"] else [],
    }


def results():
    rows = [json.loads(x) for x in FILE.read_text().splitlines()]
    return [r for r in rows if r["won"]]


def main(n):
    source = starts()
    jobs = [(*q, i) for q in source for i in range(12)]
    tmp = FILE.with_suffix(".part")
    wins = Counter()
    with ThreadPoolExecutor(n) as pool, tmp.open("x") as f:
        for j, r in enumerate(pool.map(run, jobs), 1):
            print(encode(r), file=f)
            if r["won"]:
                wins[r["hero"], r["opening"]] += 1
            if j % 300 == 0:
                print(j, len(wins), sum(wins.values()), flush=True)
    if FILE.exists():
        raise ValueError("bank already exists")
    tmp.replace(FILE)
    rows = [json.loads(x) for x in FILE.read_text().splitlines()]
    out = {
        "source": digest(Path(__file__)),
        "bank": digest(FILE),
        "actors": {k: digest(path(k) / "scratch.pt") for k in ("full", "mixed", "win")},
    }
    for h in HEROES:
        rs = [r for r in rows if r["hero"] == h]
        out[h] = {
            "attempts": len(rs),
            "openings": len({r["opening"] for r in rs}),
            "wins": sum(r["won"] for r in rs),
            "caps": sum(r["cap"] for r in rs),
            "won_openings": {s: v for (hero, s), v in wins.items() if hero == h},
        }
        print(h, out[h])
    Path("results/graph66-bank.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
