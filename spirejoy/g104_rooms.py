"""Post-hoc Act 2 test at fixed combat entries, grouped by opening, never for training."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g55_bank import offset
from g65_panel import paired
from g104_eval import file, read
from g104_play import CELLS, FACTORS, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

KEYS = (*CELLS, *(k + "_net" for k in CELLS))
STREAMS = 3
LIMIT = 48
FIELDS = ("clear", "score", "cap")


def opening(b):
    """Match zones and events at the first decision, before potions or plays."""
    if not b["zones"]:
        raise ValueError("no pre-action snapshot")
    snapshot = b["zones"][0]
    return [snapshot, b["events"][: snapshot[0]]]


def extract(row):
    h, s = row["hero"], row["opening"]
    c, e = settings("stock", h, s, False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if (
        g["end"] != row["steps"]
        or g["floor"] != row["floor"]
        or g["retry"]
        or g["practice"]
        or g["restart62"]
    ):
        raise ValueError("failed to reproduce reference")
    cases = {}
    for start, act, _, idx, room in g["gates54"]:
        if act == 2 and room in ("elite", "boss") and room not in cases:
            b = g["bosses"][str(idx)]
            cases[room] = (h, s, room, idx, g["trace54"][:start], opening(b))
    return cases


def branch(task):
    k, i, (h, s, room, idx, cut, draw) = task
    c, e = settings(k, h, s, False)
    e.update(
        SPIRE_TRAIL54="1", SPIRE_STREAM=str(104500000 + i), SPIRE_PREFIX62=encode(cut)
    )
    g = json.loads(execute(c, e).stdout)
    b = g["bosses"][str(idx)]
    if (
        g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or g["retry"]
        or g["practice"]
        or offset(g, len(cut), True) != idx
        or b["act"] != 2
        or b["room"] != room
        or opening(b) != draw
    ):
        raise ValueError(("mismatched room", k, h, room, idx, opening(b), draw))
    return [
        int(b["cleared"]),
        scalar(credit(b, limit=window(b, True))[0]),
        int("cap" in g),
    ]


def summarize(x):
    if (
        x.ndim != 4
        or x.shape[1:] != (len(KEYS), STREAMS, len(FIELDS))
        or not np.isfinite(x).all()
        or not len(x)
    ):
        raise ValueError("incomplete streams")
    by = x.mean(2)
    contrasts = [
        (a + t, b + t) for a, b in (*FACTORS, ("full", "control")) for t in ("", "_net")
    ]
    return {
        "n": len(x),
        "reps": STREAMS,
        "actors": {
            k: {
                "clear": int(x[:, j, :, 0].sum()),
                "score": float(by[:, j, 1].mean()),
                "capped_runs": int(x[:, j, :, 2].sum()),
            }
            for j, k in enumerate(KEYS)
        },
        "differences": {
            a + "-" + b: paired(by[:, KEYS.index(a), 0] - by[:, KEYS.index(b), 0])
            for a, b in contrasts
        },
    }


def main(n):
    reference = read("stock")
    out = {
        "source": digest(Path(__file__)),
        "data": digest(file("stock")),
        "actors": {k: stamp(k) for k in ("stock", *KEYS)},
    }
    with ThreadPoolExecutor(n) as pool:
        for h in HEROES:
            entries = list(pool.map(extract, [r for r in reference[h] if r["act1"]]))
            out[h] = {}
            for room in ("elite", "boss"):
                group = [item[room] for item in entries if room in item][:LIMIT]
                if len({r[1] for r in group}) != len(group):
                    raise ValueError("duplicate within room")
                tasks = [
                    (k, i * STREAMS + t, r)
                    for i, r in enumerate(group)
                    for k in KEYS
                    for t in range(STREAMS)
                ]
                print(h, room, len(group), flush=True)
                outcomes = np.array(list(pool.map(branch, tasks))).reshape(
                    len(group), len(KEYS), STREAMS, len(FIELDS)
                )
                out[h][room] = summarize(outcomes)
    Path("results/graph104-rooms.json").write_text(encode(out) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
