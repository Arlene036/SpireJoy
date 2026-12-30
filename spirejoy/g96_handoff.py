"""Condition on Practice Act 2 arrivals and swap build and combat at inference."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import HEROES, encode
from g53_screen import execute
from g65_panel import paired
from g96_eval import file, read
from g96_play import BASE, settings, stamp
from joyrm.settled30 import credit, scalar, window
from v8_collect import digest

SOURCE = "practice"
STREAM = 96200114
ARMS = {
    "reference": (SOURCE, SOURCE),
    "build": ("full", SOURCE),
    "combat": (SOURCE, "full"),
    "both": ("full", "full"),
    "mixed": ("mixed", "mixed"),
    "binary": ("binary", "binary"),
}
OUT = Path("results/graph96-handoff.json")


def origin(r):
    c, e = settings(SOURCE, r["hero"], r["opening"], False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    if (
        any(g[x] != r[x] for x in ("floor", "picks", "won"))
        or g["retry"]
        or g["practice"]
    ):
        raise ValueError("changed source")
    j = next(j for j, a, *_ in g["gates54"] if a == 2)
    fights = {k: b for k, b in g["bosses"].items() if b["act"] == 1}
    return {
        "h": r["hero"],
        "s": r["opening"],
        "cut": g["trace54"][:j],
        "before": encode(fights),
    }


def measure(item, key):
    h, s, cut = item["h"], item["s"], item["cut"]
    x, y = ARMS[key]
    c, e = settings(x, h, s, False)
    other, _ = settings(y, h, s, False)
    c[2] = other[2]
    e.update(SPIRE_TRAIL54="1", SPIRE_STREAM=str(STREAM), SPIRE_PREFIX62=encode(cut))
    g = json.loads(execute(c, e).stdout)
    if (
        g["trace54"][: len(cut)] != cut
        or g["restart62"] != len(cut)
        or g["retry"]
        or g["practice"]
        or next(j for j, a, *_ in g["gates54"] if a == 2) != len(cut)
        or encode({k: b for k, b in g["bosses"].items() if b["act"] == 1})
        != item["before"]
    ):
        raise ValueError("changed origin")
    fights = [b for b in g["bosses"].values() if b["act"] == 2]
    done = sum(b["cleared"] for b in fights)
    joy = [scalar(credit(b, limit=window(b, True))[0]) for b in fights]
    return {
        "hero": h,
        "seed": s,
        "fights": len(fights),
        "cleared": done,
        "first": int(done >= 1),
        "first_three": int(done >= 3),
        "reach": int(any(b["room"] == "boss" for b in fights)),
        "act2": int(any(b["room"] == "boss" and b["cleared"] for b in fights)),
        "won": int(g["won"]),
        "cap": int("cap" in g),
        "joy": sum(joy) / max(1, len(joy)),
    }


def contrast(x):
    a, b, c, d = (x[k] for k in ("reference", "build", "combat", "both"))
    return {
        "build": (b - a + d - c) / 2,
        "combat": (c - a + d - b) / 2,
        "joint": d - a,
        "interaction": d - b - c + a,
    }


def summarize(rows, h):
    sub = {k: [r for r in v if r["hero"] == h] for k, v in rows.items()}
    if any(len({r["seed"] for r in z}) != 1 for z in zip(*sub.values(), strict=True)):
        raise ValueError("unpaired")
    groups = {}
    for t in (
        "fights",
        "cleared",
        "first",
        "first_three",
        "reach",
        "act2",
        "won",
        "cap",
        "joy",
    ):
        x = {k: np.array([float(r[t]) for r in v]) for k, v in sub.items()}
        groups[t] = {
            "values": {
                k: float(v.mean() if t == "joy" else v.sum()) for k, v in x.items()
            },
            "effects": {k: paired(v) for k, v in contrast(x).items()},
        }
    return {"n": len(sub["reference"]), "stats": groups}


def main(n):
    data = read(SOURCE)
    cells = [r for h in HEROES for r in data[h] if r["exit59"]["entered"]]
    with ThreadPoolExecutor(n) as pool:
        roots = list(pool.map(origin, cells))
        values = {}
        for k in ARMS:
            values[k] = list(pool.map(measure, roots, [k] * len(roots)))
            print(k, len(roots), flush=True)
    report = {
        "source": digest(Path(__file__)),
        "parents": digest(file(SOURCE)),
        "stream": STREAM,
        "actors": {k: stamp(k) for k in {a for pair in ARMS.values() for a in pair}},
        "arms": ARMS,
        "heroes": {h: summarize(values, h) for h in HEROES},
    }
    (BASE / "handoff.json").write_text(encode(values))
    OUT.write_text(encode(report) + "\n")


if __name__ == "__main__":
    main(int(sys.argv[1]))
