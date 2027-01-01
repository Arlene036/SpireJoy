"""Score-only paired follow-up on a systematic sample across all four test panels."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

from g26_eval import HEROES, encode
from g53_screen import execute
from g124_play import BASE, TEST, read, settings, stamp
from joyrm.settled30 import credit, scalar, window
from joyrm.streak124 import paths
from joyrm.tail124 import score
from v8_collect import digest

OUT = Path("results/graph124-streak.json")
CACHE = BASE / "streak.json"
PANEL = [s for s in TEST if s % 250 < 32]


def manifest():
    return {
        **{
            k: digest(Path(k))
            for k in (
                "g124_streak.py",
                "joyrm/streak124.py",
                "joyrm/tail124.py",
                "joyrm/settled30.py",
            )
        },
        "actor": stamp("joint"),
    }


def one(t):
    h, s = t
    c, e = settings("joint", h, s, False)
    g = json.loads(execute(c, e).stdout)
    if g["retry"] or g["restart62"] or g["practice"] or "cap" in g:
        raise ValueError("unverified start")
    fights = g["bosses"]
    data = []
    for i in range(len(fights)):
        b = fights[str(i)]
        data.append(
            [b["act"], b["cleared"], scalar(credit(b, limit=window(b, True))[0])]
        )
    return {
        "hero": h,
        "opening": s,
        "floor": g["floor"],
        "won": g["won"],
        "fights": data,
    }


def profile(rows):
    old = new = 0
    counts = {
        "clears": 0,
        "drops": 0,
        "fixed_drops": 0,
        "fixed_flat": 0,
        "fixed_gain": 0,
    }
    for i, m in enumerate(paths(rows), 1):
        x = score(rows[:i], False)
        y = (0.60 * x["K"] + 0.40 * m) / 2
        if not x["L"] - 1e-8 <= m <= x["K"] + 1e-8 or y < new - 1e-8:
            raise ValueError("broken bounds")
        if rows[i - 1][1] and i >= 5 and rows[i - 5][0] == rows[i - 1][0]:
            counts["clears"] += 1
            counts["drops"] += int(x["late"] < old - 1e-9)
            counts["fixed_drops"] += int(y < new - 1e-9)
            counts["fixed_flat"] += int(abs(y - new) <= 1e-9)
            counts["fixed_gain"] += int(y > new + 1e-9)
        new, old = y, x["late"]
    return counts


def report():
    d = json.loads(CACHE.read_text())
    if d["source"] != manifest():
        raise ValueError("changed scorer")
    result = {"source": d["source"], "data": digest(CACHE)}
    base = read("joint")
    for h in HEROES:
        items = [r for r in d["data"] if r["hero"] == h]
        ref = [r for r in base[h] if r["opening"] in PANEL]
        if [r["opening"] for r in items] != PANEL:
            raise ValueError("missing opening")
        details = []
        for x, r in zip(items, ref, strict=True):
            rows = x["fights"]
            if (
                any(x[k] != r[k] for k in ("opening", "floor", "won"))
                or abs(score(rows, x["won"])["J"] - r["complete_j"]) > 1e-7
            ):
                raise ValueError("unmatched replay")
            details.append(profile(rows))
        result[h] = {
            "n": len(items),
            "mean": fmean(list(paths(x["fights"]))[-1] for x in items),
            **{k: sum(p[k] for p in details) for k in details[0]},
        }
    return result


if __name__ == "__main__":
    with ThreadPoolExecutor(int(sys.argv[1])) as pool:
        z = [(h, s) for h in HEROES for s in PANEL]
        CACHE.write_text(encode({"source": manifest(), "data": list(pool.map(one, z))}))
    OUT.write_text(encode(report()) + "\n")
