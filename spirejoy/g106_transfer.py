"""Measure transfer to independently generated histories. Never score a restart as a fresh run."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import numpy as np

import g104_rooms as audit
from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g106_play import CELLS, FACTORS, settings, stamp
from g106_rooms import INDEX, entrances, marker
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

KEYS = (*CELLS, *(k + "_net" for k in CELLS))
N = 4


def positions(rows, h, act, room):
    for r in rows:
        if r["hero"] != h or room not in r["points"]:
            continue
        idx, cut, snap, _ = r["points"][room]
        yield h, r["opening"], idx, cut, act, room, snap


def trial(job):
    k, i, (h, s, idx, cut, act, room, expected) = job
    c, e = settings(k, h, s, False)
    e.update(
        SPIRE_TRAIL54="1", SPIRE_STREAM=str(106800000 + i), SPIRE_PREFIX62=encode(cut)
    )
    g = json.loads(execute(c, e).stdout)
    b = g["bosses"][str(idx)]
    if (
        g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or g["retry"]
        or g["practice"]
        or offset(g, len(cut), True) != idx
        or b["act"] != act
        or b["room"] != room
        or marker(b) != expected
    ):
        raise ValueError("invalid simulated transfer")
    return audit.opening(b), [
        int(b["cleared"]),
        scalar(credit(b, limit=window(b, True))[0]),
        int("cap" in g),
    ]


def main(n):
    rows = entrances()
    out = {
        "source": digest(Path(__file__)),
        "rooms": digest(Path("g104_rooms.py")),
        "bank": digest(INDEX),
        "actors": {k: stamp(k) for k in KEYS},
    }
    with (
        ThreadPoolExecutor(n) as pool,
        patch.multiple(audit, KEYS=KEYS, STREAMS=N, FACTORS=FACTORS),
    ):
        for h in HEROES:
            out[h] = {}
            for act, room in ((2, "elite"), (2, "boss")):
                tasks = list(positions(rows, h, act, room))
                if len({q[1] for q in tasks}) != len(tasks):
                    raise ValueError("overlap")
                if not tasks:
                    continue
                print(h, act, room, len(tasks), flush=True)
                answers = list(
                    pool.map(
                        trial,
                        [
                            (k, j * N + i, r)
                            for j, r in enumerate(tasks)
                            for k in KEYS
                            for i in range(N)
                        ],
                    )
                )
                for i in range(0, len(answers), len(KEYS) * N):
                    if any(
                        snap != answers[i][0]
                        for snap, _ in answers[i : i + len(KEYS) * N]
                    ):
                        raise ValueError("different opening state")
                x = np.array([y for _, y in answers]).reshape(
                    len(tasks), len(KEYS), N, 3
                )
                d = audit.summarize(x)
                d["natural"] = sum(
                    room in r["points"] and r["points"][room][-1] == 0
                    for r in rows
                    if r["hero"] == h
                )
                d["fresh_initial"] = sum(r["hero"] == h for r in rows)
                out[h][str(act) + "_" + room] = d
    Path("results/graph106-transfer.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
