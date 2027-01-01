"""Revisit observed Scratch 121 Act 2 boss decisions at three positions."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from g26_eval import encode
from g53_screen import execute
from g112_bank import start_key
from g121_bank import FIELDS, REPS, sweep
from g121_late import settings, stamp
from g122_entries import BASE, file, load
from v8_collect import digest

ROOT = BASE / "forks"
MARK = ROOT / "complete.json"


def points(g, i):
    options = [
        j
        for j, k, _, kind, a, *_ in g["probes51"]
        if k == i and a == 2 and kind == 1 and g["trace54"][j][2] > 1
    ]
    if not options:
        return {}
    result = {}
    for key, j in zip(
        ("start", "middle", "last"),
        (options[0], options[len(options) // 2], options[-1]),
        strict=True,
    ):
        if j not in result.values():
            result[key] = j
    return result


def source():
    return {
        "code": digest(Path(__file__)),
        "inputs": digest(file("hold")),
        "sweep": digest(Path("g121_bank.py")),
        "actor": stamp("joint"),
    }


def tasks():
    return [t for t in load("hold") if t["origin"][1] == "joint"]


def path(t, k):
    return ROOT / f"{t['hero']}-{t['opening']}-{k}.npz"


def collect(t):
    c, e = settings("joint", t["hero"], t["opening"], False)
    e["SPIRE_TRAIL54"] = "1"
    g = json.loads(execute(c, e).stdout)
    i = t["first"]
    b = g["bosses"][str(i)]
    if (
        start_key(b) != t["key"]
        or g["trace54"][: len(t["cut"])] != t["cut"]
        or int(b["cleared"]) != t["facts"]["clear"]
        or g["restart62"]
    ):
        raise ValueError("historical entry mismatch")
    record = {}
    for k, j in points(g, i).items():
        p = path(t, k)
        record[k] = {
            "id": digest(p) if p.exists() else sweep(c, e, g, 1, j, i, p),
            "index": j,
            "probe": next(x[5] for x in g["probes51"] if x[0] == j),
        }
    return record


def read():
    d = json.loads(MARK.read_text())
    if d["source"] != source():
        raise ValueError("different inputs")
    for t, record in zip(tasks(), d["files"], strict=True):
        for k, v in record.items():
            if v["id"] == "cap":
                continue
            p = path(t, k)
            if digest(p) != v["id"]:
                raise ValueError("bad digest")
            with np.load(p) as f:
                r = {a: b.item() if not b.ndim else b for a, b in f.items()}
            if (
                r["index"] != v["index"]
                or r["dtype"] != 1
                or r["results"].shape != (REPS, r["n_classes"], len(FIELDS))
            ):
                raise ValueError("bad menu")
            yield t, k, r, v["probe"]


def main(n):
    ROOT.mkdir(exist_ok=True)
    before = source()
    mark = ROOT / "origin.json"
    if mark.exists() and json.loads(mark.read_text()) != before:
        raise ValueError("stale bank")
    mark.write_text(encode(before))
    data = []
    with ProcessPoolExecutor(n) as p:
        for v in p.map(collect, tasks()):
            data.append(v)
            if len(data) % 10 == 0:
                print(len(data), flush=True)
    if before != source():
        raise ValueError("sources changed")
    MARK.write_text(encode({"source": before, "files": data}))
    print(sum(1 for _ in read()), "menus", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
