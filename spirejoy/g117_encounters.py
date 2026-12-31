"""Recover observed late Act 2 fights from a frozen self-play prefix."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import HEROES, encode
from g53_screen import execute
from g112_bank import file, load, start_key
from g116_play import settings, stamp
from v8_collect import digest

BASE = Path("runs/g117")
TEST = [b + i for b in (282100000, 282300000, 282500000, 282700000) for i in range(250)]
STREAM = 117010000


def run(record, stream, mode="standard", dst=None, actor=None):
    h, s = record["hero"], record["opening"]
    if actor is None:
        c, e = settings("control_net" if mode == "net" else "control", h, s, False)
    else:
        c, e = actor(mode, h, s, False)
    if actor is None:
        if mode not in ("net", "standard", "cold", "saving", "reserve"):
            raise ValueError("unknown mode")
        if mode in ("cold", "saving"):
            e["SPIRE_FAMILIES60"] = "0.30,1,1"
        if mode in ("reserve", "saving"):
            e["SPIRE_BLIND51"] = "3,4,30,110,1001,150,35,4"
    cut = record["cut"]
    e.update(SPIRE_STREAM=str(stream), SPIRE_PREFIX62=encode(cut), SPIRE_TRAIL54="1")
    if dst is not None:
        c[5:7] = ["trace-cal", dst]
    g = json.loads(execute(c, e).stdout)
    b = g["bosses"][str(record["first"])]
    if (
        g["restart62"] != len(cut)
        or g["trace54"][: len(cut)] != cut
        or g["retry"]
        or g["practice"]
        or len(g["trace54"]) != g["end"]
        or b["act"] != 2
        or start_key(b) != record["key"]
        or ("cap" in g and g["cap"][0] != "turns")
    ):
        raise ValueError("unmatched fight entry")
    return g


def select(r):
    g = run(r, STREAM)
    steps = g["trace54"]
    idx = r["first"]
    points = {}
    for j, a, _, i, room in g["gates54"]:
        if (
            a == 2
            and i is not None
            and room
            and j < len(steps)
            and steps[j][0] in (1, 2)
        ):
            points.setdefault(i, j)
    if points.get(idx) != len(r["cut"]):
        raise ValueError("no start")
    selected = []
    for i, j in points.items():
        b = g["bosses"][str(i)]
        n = i - idx + 1
        loss = not b["cleared"] and "cap" not in g
        if n == 4 or (n >= 3 and loss):
            selected.append(
                {
                    "hero": r["hero"],
                    "opening": r["opening"],
                    "first": i,
                    "number": n,
                    "room": b["room"],
                    "lost": loss,
                    "key": start_key(b),
                    "cut": steps[:j],
                }
            )
    if len(selected) > 2 or sum(s["lost"] for s in selected) > 1:
        raise ValueError("unexpected duplicates")
    return selected


def signature(split):
    return {
        "split": split,
        "code": digest(Path(__file__)),
        "source": digest(file(split)),
        "model": stamp("control"),
    }


def path(split):
    return BASE / f"encounters-{split}.json"


def records(split, n=None):
    src = load(split)
    data = [r for h in HEROES for r in src[h]]
    f = path(split)
    if n and not f.exists():
        with ThreadPoolExecutor(n) as pool:
            rows = [r for group in pool.map(select, data) for r in group]
        f.write_text(encode([signature(split), rows]))
    key, rows = json.loads(f.read_text())
    if (
        key != signature(split)
        or len({(v["hero"], v["opening"], v["first"]) for v in rows}) != len(rows)
        or set(TEST) & {v["opening"] for v in rows}
    ):
        raise ValueError("stale or overlapping starts")
    return rows


if __name__ == "__main__":
    for key in ("train", "hold"):
        rows = records(key, int(sys.argv[1]))
        for h in HEROES:
            hh = [v for v in rows if v["hero"] == h]
            print(
                key,
                h,
                len(hh),
                sum(v["number"] == 4 for v in hh),
                sum(v["lost"] for v in hh),
                flush=True,
            )
