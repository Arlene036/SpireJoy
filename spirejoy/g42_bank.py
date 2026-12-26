"""Record the frozen actor's natural Act I boss and Act II starts on new openings."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, STREAM, encode, identity
from g39_bank import last_boss
from g39_play import BIN, collect
from g40_bank import second_act
from v8_collect import digest

PRE = Path("runs/g41/hold/step128")
OUT = Path("runs/g42")
FIRST = 132010000
N = 4096
RESERVE = 512


def source():
    expected = json.loads(Path("results/graph41.json").read_text())["locks"]["hold41"]
    if expected["model"] != identity(PRE) or expected["runner"] != digest(BIN):
        raise ValueError("parent changed")
    return {
        "model": identity(PRE),
        "stream": STREAM,
        "driver": digest(Path(__file__)),
        "runner": digest(BIN),
    }


def row(job):
    h, s = job
    r, g = collect(PRE, h, s, STREAM)
    return [h, s, r["cap"], bool(last_boss(g)), bool(second_act(g)), r["won"]]


def jobs():
    return ((h, s) for s in range(FIRST, FIRST + N) for h in HEROES)


def bank(test=False):
    d = json.loads((OUT / "bank.json").read_text())
    if d["source"] != source() or [(x[0], x[1]) for x in d["rows"]] != list(jobs()):
        raise ValueError("incomplete starts")
    return {
        h: {
            name: [
                r[1]
                for r in d["rows"]
                if r[0] == h
                and not r[2]
                and r[i]
                and (r[1] >= FIRST + N - RESERVE) == test
            ]
            for name, i in (("boss", 3), ("late", 4))
        }
        for h in HEROES
    }


def collect_all(workers):
    start = source()
    rows = []
    with ThreadPoolExecutor(workers) as pool:
        for x in pool.map(row, jobs()):
            rows.append(x)
            if len(rows) % 1024 == 0:
                print(
                    len(rows),
                    [sum(r[0] == h and r[4] for r in rows) for h in HEROES],
                    flush=True,
                )
    if start != source():
        raise ValueError("changed parent")
    with (OUT / "bank.json").open("x") as f:
        f.write(encode({"source": start, "rows": rows}))
    for test in (False, True):
        print(
            test, {h: {k: len(a) for k, a in v.items()} for h, v in bank(test).items()}
        )


if __name__ == "__main__":
    collect_all(int(sys.argv[1]))
