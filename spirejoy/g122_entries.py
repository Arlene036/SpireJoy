"""Replay retired self-play first, select by reached room only and export prefixes."""

import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import g119_play
import g120_tail
import g121_late
from g26_eval import HEROES, encode
from g53_screen import execute
from g112_bank import start_key
from g119_entries import RETIRED
from v8_collect import digest

BASE = Path("runs/g122")
TEST = [b + i for b in (297100000, 297300000, 297500000, 297700000) for i in range(250)]
SOURCES = {"train": (g119_play, g120_tail), "hold": (g121_late,)}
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
    used = set(TEST) | set(RETIRED)
    for key, group in SOURCES.items():
        for m in group:
            if used.intersection(m.TEST):
                raise ValueError(("overlap", key))
            used.update(m.TEST)
    for m in SOURCES[part]:
        obj = json.loads(Path(f"results/graph{m.__name__[1:4]}.json").read_text())
        found = {h: {} for h in HEROES}
        for k in (
            ["joint"] + [q for q in m.ARMS if q != "joint"]
            if part == "hold"
            else m.ARMS
        ):
            if obj["files"][k] != digest(m.file(k)) or obj["locks"][k] != m.stamp(k):
                raise ValueError(("changed policy", m.__name__, k))
            with m.file(k).open() as f:
                header = json.loads(next(f))
                if header != m.stamp(k):
                    raise ValueError("bad header")
                for line in f:
                    if not re.search(r'"reached2boss":\s*1', line):
                        continue
                    r = json.loads(line)
                    if not r["reached2boss"]:
                        continue
                    found[r["hero"]].setdefault(r["opening"], (k, r["trace54"]))
        for h, u in found.items():
            keys = sorted(u)
            if part == "train":
                if len(keys) < 64:
                    raise ValueError("too few entries")
                keys = keys[:64]
            for s in keys:
                yield part, m.__name__, h, s, *u[s]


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
    for j, a, f, i, room in g["gates54"]:
        if i is not None and j < g["end"] and a == 2 and room == "boss":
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
