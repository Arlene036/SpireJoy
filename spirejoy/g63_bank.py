"""Training-only self-play roots. No card, graph score or human filter."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g62_bank import sample, source
from g63_pilot import BASE
from v8_collect import digest

FIRST = 166100000
N = 8192
BANK = BASE / "starts.jsonl"


def jobs():
    return [(h, s) for s in range(FIRST, FIRST + N) for h in HEROES]


def header():
    return {"parent": source(), "script": digest(Path(__file__))}


def read():
    with BANK.open() as f:
        if json.loads(next(f)) != header():
            raise ValueError("stale bank")
        rows = list(map(json.loads, f))
    if [(x["hero"], x["opening"]) for x in rows] != jobs():
        raise ValueError("bank holes")
    return rows


def main(n):
    BASE.mkdir(exist_ok=True, parents=True)
    if BANK.exists():
        read()
        return
    tmp = BANK.with_suffix(".part")
    old = []
    if tmp.exists():
        with tmp.open() as f:
            if json.loads(next(f)) != header():
                raise ValueError("bank changed")
            old = list(map(json.loads, f))
            if [(x["hero"], x["opening"]) for x in old] != jobs()[: len(old)]:
                raise ValueError("resume mismatch")
    c = Counter((x["hero"], x["act"]) for x in old)
    with tmp.open("a") as f, ThreadPoolExecutor(n) as pool:
        if not f.tell():
            print(encode(header()), file=f)
        for i, r in enumerate(pool.map(sample, jobs()[len(old) :]), len(old) + 1):
            print(encode(r), file=f)
            c[r["hero"], r["act"]] += 1
            if i % 1024 == 0:
                f.flush()
                print(i, [(c[h, 2], c[h, 3]) for h in HEROES], flush=True)
    if BANK.exists():
        raise ValueError("concurrent writer")
    tmp.replace(BANK)
    read()


if __name__ == "__main__":
    main(int(sys.argv[1]))
