"""Turn retired evaluation openings into disjoint natural Act 2 prefix banks."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g112_bank import extract
from g118_play import TEST as RETIRED
from g118_play import read, settings, stamp
from v8_collect import digest

BASE = Path("runs/g119")
TEST = [b + i for b in (288100000, 288300000, 288500000, 288700000) for i in range(250)]
ACTORS = (
    "joint",
    "upstream",
    "boost",
    "imitate",
    "parent",
    "terminal",
    "off",
    "combat_only",
    "build_only",
)
SPLIT = {"train": (set(RETIRED[:740]), 256), "hold": (set(RETIRED[740:]), 80)}


def file(part):
    return BASE / f"starts-{part}.json"


def source():
    return {
        "collector": digest(Path(__file__)),
        "sources": {k: sha256(encode(stamp(k)).encode()).hexdigest() for k in ACTORS},
    }


def select():
    by = {h: {} for h in HEROES}
    for k in ACTORS:
        for h, rows in read(k).items():
            for r in rows:
                if r["exit59"]["entered"]:
                    by[h].setdefault(r["opening"], (k, r["trace54"]))
    for part, (allowed, n) in SPLIT.items():
        for h, m in by.items():
            ids = sorted(allowed & m.keys())
            if len(ids) < n:
                raise ValueError((part, h, len(ids)))
            for s in ids[:n]:
                yield part, h, s, *m[s]


def replay(task):
    part, h, s, k, expected = task
    c, e = settings(k, h, s, True)
    e.update(SPIRE_TRAIL54="1")
    p = execute(c, e)
    logs = map(json.loads, p.stderr.splitlines())
    steps = [x for x in logs if isinstance(x, list) and len(x) == 4]
    g = json.loads(p.stdout)
    if sha256(encode(steps).encode()).hexdigest() != expected or len(steps) != g["end"]:
        raise ValueError((k, h, s, "changed actions"))
    entry = extract(g, h, s)
    if not entry:
        raise ValueError("missing prefix")
    return part, dict(entry, origin=k)


def load(part):
    d = json.loads(file(part).read_text())
    ids, n = SPLIT[part]
    if d["source"] != source() or set(TEST) & ids:
        raise ValueError("invalid inputs")
    for h in HEROES:
        seeds = [r["opening"] for r in d["rows"] if r["hero"] == h]
        if len(seeds) != n or len(set(seeds) & ids) != n:
            raise ValueError("bad cohort")
    return d["rows"]


if __name__ == "__main__":
    tasks = list(select())
    rows = {k: [] for k in SPLIT}
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        for i, (p, r) in enumerate(pool.map(replay, tasks)):
            rows[p].append(r)
            if i % 100 == 0:
                print(i, flush=True)
    for p, v in rows.items():
        with file(p).open("x") as fh:
            fh.write(encode({"source": source(), "rows": v}))
        print(p, len(load(p)))
