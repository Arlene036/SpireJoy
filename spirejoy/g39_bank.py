"""Collect reproducible first-Boss starting states on disjoint, self-play-only openings."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g30_rollout import BIN, collect
from v8_collect import digest

PARENT = Path("runs/g38/course/step160")
OUT = Path("runs/g39")
FIRST = 129010000
N = 4096
BATCH = 128


def source():
    actor = identity(PARENT)
    if (
        actor
        != json.loads(Path("results/graph38.json").read_text())["locks"]["course"][
            "model"
        ]
    ):
        raise ValueError("changed parent")
    return {
        "model": actor,
        "runner": digest(BIN),
        "stream": STREAM,
        "driver": digest(Path(__file__)),
    }


def last_boss(g):
    for k, b in sorted(g["bosses"].items(), key=lambda item: int(item[0])):
        if b["room"] == "boss" and b["act"] == 1:
            return k, b
    return None


def row(job):
    h, s = job
    r, g = collect(PARENT, h, s, STREAM)
    found = last_boss(g)
    return [
        h,
        s,
        r["cap"],
        found[0] if found and not r["cap"] else None,
        found[1]["boss"] if found else None,
    ]


def bank():
    data = json.loads((OUT / "bank.json").read_text())
    if data["input"] != source() or [(r[0], r[1]) for r in data["rows"]] != list(
        jobs()
    ):
        raise ValueError("different starting conditions")
    return {
        h: [
            s
            for hero, s, cap, key, _ in data["rows"]
            if hero == h and not cap and key is not None
        ]
        for h in HEROES
    }


def jobs():
    return ((h, s) for s in range(FIRST, FIRST + N) for h in HEROES)


def main(n):
    before = source()
    rows = []
    with ThreadPoolExecutor(n) as pool:
        for v in pool.map(row, jobs()):
            rows.append(v)
            if len(rows) % (BATCH * 2) == 0:
                print(
                    len(rows),
                    [sum(r[0] == h and r[3] is not None for r in rows) for h in HEROES],
                    flush=True,
                )
    if source() != before:
        raise ValueError("changed during collection")
    (OUT / "bank.json").write_text(encode({"input": before, "rows": rows}))
    print({h: len(x) for h, x in bank().items()})


if __name__ == "__main__":
    main(int(sys.argv[1]))
