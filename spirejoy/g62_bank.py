"""A10 training-only prefixes from the project's own strict two-stage actor."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g61_stages import settings, stamp
from v8_collect import digest

BASE = Path("runs/g62")
FIRST = 164000000
COUNT = 6144
BANK = BASE / "bank.jsonl"


def source():
    return {"code": digest(Path(__file__)), "actor": stamp("strict"), "greedy": True}


def jobs():
    return [(h, s) for s in range(FIRST, FIRST + COUNT) for h in HEROES]


def sample(job):
    h, s = job
    c, e = settings("strict", h, s)
    c[5] = "eval"
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if (
        g["practice"]
        or g["retry"]
        or len(g["trace54"]) != g["end"]
        or ("cap" in g and (g["cap"][0] != "turns" or g["won"]))
    ):
        raise ValueError("unexpected bank trajectory")
    gates = g["gates54"]
    act = max(x[1] for x in gates)
    return {
        "hero": h,
        "opening": s,
        "floor": g["floor"],
        "won": int(g["won"]),
        "cap": int("cap" in g),
        "act": act,
        "gates": gates if act >= 2 else [],
        "actions": g["trace54"] if act >= 2 else [],
    }


def read():
    with BANK.open() as f:
        if json.loads(next(f)) != source():
            raise ValueError("bank drift")
        rows = list(map(json.loads, f))
    if [(r["hero"], r["opening"]) for r in rows] != jobs():
        raise ValueError("bank holes")
    return rows


def main(n):
    initial = source()
    tmp = BANK.with_suffix(".part")
    BASE.mkdir(exist_ok=True, parents=True)
    with tmp.open("x") as out, ThreadPoolExecutor(n) as pool:
        print(encode(initial), file=out)
        a = b = w = 0
        for i, r in enumerate(pool.map(sample, jobs()), 1):
            print(encode(r), file=out)
            a += r["act"] >= 2
            b += r["act"] >= 3
            w += r["won"]
            if i % 512 == 0:
                out.flush()
                print(i, a, b, w, flush=True)
    if initial != source() or BANK.exists():
        raise ValueError("bank changed")
    tmp.replace(BANK)
    read()


if __name__ == "__main__":
    main(int(sys.argv[1]))
