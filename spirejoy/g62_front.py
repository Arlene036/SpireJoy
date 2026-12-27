"""Expand the last encounter under frozen self-play, offline and training-only."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g61_stages import FOLDERS
from g62_expand import BASE, EXTRA, bosses, load, read, setup, source
from v8_collect import digest

FRONT = BASE / "front.jsonl"


def original():
    rows = read()
    return rows + load(rows)


def signature():
    return {**source(), str(EXTRA): digest(EXTRA), "generator": digest(Path(__file__))}


def roots(data):
    seen = set()
    for r in data:
        if len(bosses(r)) != 2:
            continue
        seq = r["actions"][: bosses(r)[1]]
        key = (r["hero"], r["opening"], encode(seq))
        if key not in seen:
            seen.add(key)
            yield key[0], key[1], seq


def attempts(data):
    for h, s, seq in roots(data):
        for k in range(32):
            yield h, s, seq, k + 301


def sample(job):
    h, s, seq, u = job
    c, e = setup(FOLDERS["strict"], h, s, u, "unit" if u % 2 else "fight", seq)
    e.update(SPIRE_TRAIL54="1")
    g = json.loads(execute(c, e).stdout)
    if (
        g["trace54"][: len(seq)] != seq
        or g["end"] != len(g["trace54"])
        or g["restart62"] != len(seq)
        or g["practice"]
        or g["retry"]
        or ("cap" in g and (g["won"] or g["cap"][0] != "turns"))
    ):
        raise ValueError("bad suffix")
    return {
        "hero": h,
        "opening": s,
        "stream": u,
        "won": int(g["won"]),
        "cap": int("cap" in g),
        "start": len(seq),
        "end": g["end"],
        "actions": g["trace54"] if g["won"] else [],
    }


def verify(data):
    with FRONT.open() as f:
        if json.loads(next(f)) != signature():
            raise ValueError("changed sources")
        samples = list(map(json.loads, f))
    for (h, s, p, u), r in zip(attempts(data), samples, strict=True):
        if (
            (h, s, len(p), u) != (r["hero"], r["opening"], r["start"], r["stream"])
            or r["won"]
            and r["actions"][: len(p)] != p
        ):
            raise ValueError("bad root")
    return samples


def main(n):
    src = signature()
    data = original()
    tmp = FRONT.with_suffix(".part")
    print("roots", len(list(roots(data))), flush=True)
    with tmp.open("x") as f, ThreadPoolExecutor(n) as pool:
        print(encode(src), file=f)
        w = 0
        for i, r in enumerate(pool.map(sample, attempts(data)), 1):
            print(encode(r), file=f)
            w += r["won"]
            if i % 128 == 0:
                print(i, w, flush=True)
    if src != signature() or FRONT.exists():
        raise ValueError("drift")
    tmp.replace(FRONT)
    rows = verify(data)
    for h in HEROES:
        rs = [x for x in rows if x["hero"] == h]
        print(
            h,
            len(rs),
            sum(x["won"] for x in rs),
            len({x["opening"] for x in rs if x["won"]}),
        )


if __name__ == "__main__":
    main(int(sys.argv[1]))
