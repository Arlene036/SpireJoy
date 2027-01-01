"""Replay retired self-play first, select by reached room only and export prefixes."""

import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import g123_play as frozen
from g26_eval import HEROES, encode
from g53_screen import execute
from g112_bank import start_key
from g119_entries import RETIRED
from v8_collect import digest

BASE = Path("runs/g124")
TEST = [b + i for b in (301100000, 301300000, 301500000, 301700000) for i in range(250)]
SOURCES = {"train": (frozen,), "hold": (frozen,)}
MODULES = {m.__name__: m for v in SOURCES.values() for m in v}


def file(part):
    return BASE / (part + "-starts.json")


def source(part):
    return {
        "code": digest(Path(__file__)),
        "reports": {
            m.__name__: digest(Path(f"results/graph{m.__name__[1:4]}.json"))
            for m in SOURCES[part]
        },
    }


def jobs(part):
    m = frozen
    if set(TEST) & (set(m.TEST) | set(RETIRED)):
        raise ValueError("test reused")
    k = "joint"
    old = json.loads(Path("results/graph123.json").read_text())
    if old["files"][k] != digest(m.file(k)) or old["locks"][k] != m.stamp(k):
        raise ValueError("parent changed")
    with m.file(k).open() as f:
        if json.loads(next(f)) != m.stamp(k):
            raise ValueError("header mismatch")
        rows = [
            r
            for r in map(json.loads, f)
            if r["act1"]
            and r["exit59"]["fights"] >= 3 + r["opening"] % 2
            and ((r["opening"] % 250 < 170) == (part == "train"))
        ]
    for h in HEROES:
        data = sorted((r["opening"], r["trace54"]) for r in rows if r["hero"] == h)
        if part == "train":
            if len(data) < 72:
                raise ValueError("too few arrivals")
            data = data[:72]
        for opening, expected in data:
            yield part, m.__name__, h, opening, k, expected


def recover(task):
    _part, label, h, s, k, expected = task
    m = MODULES[label]
    cmd, env = m.settings(k, h, s, True)
    env["SPIRE_TRAIL54"] = "1"
    proc = execute(cmd, env)
    g = json.loads(proc.stdout)
    steps = [
        v
        for v in map(json.loads, proc.stderr.splitlines())
        if isinstance(v, list) and len(v) == 4
    ]
    if (
        sha256(encode(steps).encode()).hexdigest() != expected
        or len(steps) != g["end"]
        or g["practice"]
        or g["restart62"]
        or g["retry"]
        or len(g["trace54"]) != g["end"]
    ):
        raise ValueError(("unverified prefix", task))
    n = 0
    for j, a, f, i, room in g["gates54"]:
        if i is not None and j < g["end"] and a == 2 and room:
            n += 1
            if n != 3 + s % 2:
                continue
            b = g["bosses"][str(i)]
            if b["act"] != a or b["room"] != room or g["trace54"][j][0] not in (1, 2):
                raise ValueError("bad start")
            return {
                "hero": h,
                "opening": s,
                "cut": g["trace54"][:j],
                "first": i,
                "key": start_key(b),
                "room": room,
                "floor": f,
                "origin": [label, k],
                "facts": {
                    "enemy": b["boss"],
                    "clear": int(b["cleared"]),
                    "turns": b["turns"],
                    "count": sum(x[1] == i and x[3] == 1 for x in g["probes51"]),
                },
            }
    raise ValueError(("no start", task))


def load(part):
    d = json.loads(file(part).read_text())
    keys = {(r["hero"], r["opening"]) for r in d["rows"]}
    if (
        d["source"] != source(part)
        or len(keys) != len(d["rows"])
        or not all((s % 250 < 170) == (part == "train") for h, s in keys)
        or not all(any(s in m.TEST for m in SOURCES[part]) for h, s in keys)
    ):
        raise ValueError("unverified data")
    return d["rows"]


if __name__ == "__main__":
    for part in sys.argv[2:] or SOURCES:
        tasks = list(jobs(part))
        with ThreadPoolExecutor(int(sys.argv[1])) as ex:
            result = list(ex.map(recover, tasks))
        with file(part).open("x") as f:
            print(encode({"source": source(part), "rows": result}), file=f)
        print(part, Counter(r["hero"] for r in load(part)), flush=True)
