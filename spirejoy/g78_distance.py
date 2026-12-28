"""New policy streams at revisited starts. Descriptive only, including the unmatched bank."""

import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g53_screen import execute
from g78_front import FILE
from g78_play import BASE, settings, stamp
from g78_schedule import PLAN
from v8_collect import digest

ARMS = ("base", "strict", "win", "full", "joy")


def cases():
    pool = {}
    seen = set()
    for i, group in enumerate(json.loads(PLAN.read_text())[64:]):
        for h, s, kind, p, _ in group:
            if kind in ("finish", "late"):
                seen.add(s)
                part = (
                    ("boss_early", "boss_q2", "boss_q3", "boss_q4")[3 - i // 8]
                    if kind == "finish"
                    else ("last", "penultimate")[i // 16]
                )
                pool[h, s, part, encode(p)] = 12
    with FILE.open() as log:
        next(log)
        for r in map(json.loads, log):
            h, s, p = r["hero"], r["opening"], r["actions"][: r["start"]]
            if s not in seen:
                pool[h, s, "other", encode(p)] = 2
    return [
        (h, s, k, p, 7900000 + 16 * i + j)
        for i, ((h, s, k, p), n) in enumerate(pool.items())
        for j in range(n)
    ]


def play(item):
    name, (h, s, k, p, u) = item
    cmd, env = settings(name, h, s, False)
    env.update(SPIRE_PREFIX62=p, SPIRE_STREAM=str(u), SPIRE_TRAIL54="1")
    g = json.loads(execute(cmd, env).stdout)
    n = g["restart62"]
    if (
        g["retry"]
        or g["practice"]
        or encode(g["trace54"][:n]) != p
        or n >= g["end"]
        or "cap" in g
    ):
        raise ValueError("invalid prefix or censored suffix")
    return [h, k, s, u, int(g["won"]), g["trace54"][n]]


def run(name, workers, tests):
    path = BASE / (name + ".distance")
    header = {
        "actor": stamp(name),
        "file": digest(FILE),
        "plan": digest(PLAN),
        "code": digest(Path(__file__)),
    }
    if not path.exists():
        path.write_text(encode(header) + "\n")
    with path.open() as f:
        if json.loads(next(f)) != header:
            raise ValueError("stale distance test")
        rows = list(map(json.loads, f))
    with ThreadPoolExecutor(workers) as pool, path.open("a") as f:
        for row in pool.map(play, ((name, item) for item in tests[len(rows) :])):
            rows.append(row)
            print(encode(row), file=f, flush=True)
    if any(
        row[:4] != [h, k, s, u]
        for row, (h, s, k, p, u) in zip(rows, tests, strict=True)
    ):
        raise ValueError("different starts")
    print(name, len(rows), sum(r[4] for r in rows), flush=True)
    return rows


def reduce(rows):
    out = {}
    for a, group in rows.items():
        by = defaultdict(list)
        for r, t in zip(group, rows["full"], strict=True):
            if r[:4] != t[:4] or r[5][::2] != t[5][::2]:
                raise ValueError("different decision")
            by[r[0] + "/" + r[1]].append((r, t))
        out[a] = {
            k: {
                "openings": len({r[2] for r, t in z}),
                "roots": len({(r[3] - 7900000) // 16 for r, t in z}),
                "n": len(z),
                "wins": sum(r[4] for r, t in z),
                "different_action": sum(r[5][1] != t[5][1] for r, t in z),
                "only_here": sum(r[4] > t[4] for r, t in z),
                "only_full": sum(r[4] < t[4] for r, t in z),
            }
            for k, z in by.items()
        }
    return out


def main(workers, arms):
    tests = cases()
    rows = {k: run(k, workers, tests) for k in arms or ARMS}
    if not arms:
        record = {
            "actors": {k: stamp(k) for k in ARMS},
            "bank": digest(FILE),
            "plan": digest(PLAN),
            "code": digest(Path(__file__)),
            "log": {k: digest(BASE / (k + ".distance")) for k in ARMS},
            "performance": reduce(rows),
        }
        Path("results/graph78-distance.json").write_text(encode(record) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
