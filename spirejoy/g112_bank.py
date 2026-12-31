"""Prefix-only Act 2 resets. Never rank openings by downstream results."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g111_rescue import settings, stamp
from v8_collect import digest

BASE = Path("runs/g112")
TEST = [b + i for b in (272100000, 272300000, 272500000, 272700000) for i in range(250)]
SPLIT = {"train": (271100000, 128), "hold": (271300000, 64)}
WIDTH = 96


def signature():
    return {
        "actor": stamp("blend"),
        "collector": digest(Path(__file__)),
        "splits": {k: list(v) for k, v in SPLIT.items()},
    }


def file(split):
    return BASE / f"entries-{split}.json"


def start_key(b):
    # Initial automatic events stop at the first hand decision. Zones include
    # the instance order so a different draw or identity mapping fails closed.
    v = {k: b[k] for k in ("boss", "room", "act", "original")}
    v["first"] = b["zones"][:1]
    return sha256(encode(v).encode()).hexdigest()


def extract(g, h, s):
    if g["restart62"] or g["practice"] or g["retry"] or len(g["trace54"]) != g["end"]:
        raise ValueError("non-natural collection")
    for j, act, floor, idx, room in g["gates54"]:
        if act == 2 and room and idx is not None and j < g["end"]:
            b = g["bosses"][str(idx)]
            if b["act"] != act or g["trace54"][j][0] not in (1, 2):
                raise ValueError("bad entry")
            return {
                "hero": h,
                "opening": s,
                "cut": g["trace54"][:j],
                "first": idx,
                "key": start_key(b),
                "room": room,
                "floor": floor,
            }
    return None


def one(job):
    h, s = job
    c, e = settings("blend", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    return extract(json.loads(execute(c, e).stdout), h, s)


def load(split):
    obj = json.loads(file(split).read_text())
    base, n = SPLIT[split]
    if obj["source"] != signature():
        raise ValueError("changed source")
    for i, h in enumerate(HEROES):
        rows = obj["rows"][h]
        seeds = [v["opening"] for v in rows]
        if (
            len(rows) != n
            or sorted(set(seeds)) != seeds
            or any(
                r["hero"] != h
                or not base <= r["opening"] < base + 20000
                or (r["opening"] - base) % 2 != i
                or r["opening"] in TEST
                for r in rows
            )
        ):
            raise ValueError("bad selection")
    return obj["rows"]


def main(split, n):
    p = file(split)
    if p.exists():
        load(split)
        return
    base, need = SPLIT[split]
    data = {h: [] for h in HEROES}
    attempts = {h: 0 for h in HEROES}
    source = signature()
    with ThreadPoolExecutor(n) as pool:
        for i in range(0, 9600, WIDTH):
            jobs = [
                (h, base + 2 * j + u)
                for j in range(i, i + WIDTH)
                for u, h in enumerate(HEROES)
                if len(data[h]) < need
            ]
            if not jobs:
                break
            for (h, s), r in zip(jobs, pool.map(one, jobs), strict=True):
                attempts[h] += 1
                if r and len(data[h]) < need:
                    data[h].append(r)
            print(split, attempts, [len(v) for v in data.values()], flush=True)
    if source != signature() or any(len(data[h]) != need for h in HEROES):
        raise ValueError("insufficient starts")
    p.write_text(encode({"source": source, "rows": data, "attempts": attempts}))
    load(split)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
