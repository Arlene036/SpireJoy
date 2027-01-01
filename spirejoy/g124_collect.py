"""Paired Act 2 autonomous sequences. Record sampled rows only for training."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g26_eval import encode
from g117_encounters import run
from g117_replay import measure
from g118_bank import score
from g122_salt import BIN
from g123_play import settings as original
from g123_play import stamp
from g124_entries import BASE, file, load
from joyrm.tail124 import evaluate
from v8_collect import digest

REPS = 8
STREAM = 124100000
ROOT = BASE / "sequences"


def manifest():
    return {
        "code": digest(Path(__file__)),
        "starts": digest(file("train")),
        "binary": digest(BIN),
        "parent": stamp("joint"),
        "reps": REPS,
        "stream": STREAM,
        "scorer": digest(Path("joyrm/tail124.py")),
        "protocol": digest(Path("GRAPH124_PLAN.md")),
    }


def jobs():
    for t in load("train"):
        for i in range(REPS):
            yield t, i


def collect(job):
    t, i = job
    f = ROOT / f"{t['hero']}-{t['opening']}-{i}.bin"
    p = f.with_suffix(".json")
    if p.exists():
        if json.loads(p.read_text())["data"] != digest(f):
            raise ValueError("trace changed")
        return digest(p)

    def settings(*args):
        c, e = original(*args)
        c[0] = BIN
        e["SPIRE_SAMPLE122"] = str(1000000007 * (STREAM + i) + t["opening"])
        return c, e

    g = run(t, STREAM + i, "joint", f, settings)
    x = measure(t, g)
    res = score(g, t["first"], 2, len(t["cut"]))
    v = g["bosses"][str(t["first"])]
    if v["room"] != t["room"] or v["act"] != 2:
        raise ValueError("different encounter")
    x.update(
        file=str(f),
        data=digest(f),
        hero=t["hero"],
        opening=t["opening"],
        stream=i,
        terminal=res[0],
        **evaluate(g, res[0]),
        offsets=[(a[0], a[5]) for a in g["probes51"] if a[1] == t["first"]],
    )
    tmp = p.with_suffix(".tmp")
    tmp.write_text(encode(x))
    tmp.replace(p)
    return digest(p)


def gather():
    info = json.loads((ROOT / "complete.json").read_text())
    if info["source"] != manifest():
        raise ValueError("input changed")
    group = []
    for (t, i), key in zip(jobs(), info["records"], strict=True):
        p = ROOT / f"{t['hero']}-{t['opening']}-{i}.json"
        row = json.loads(p.read_text())
        if digest(p) != key or (row["hero"], row["opening"], row["stream"]) != (
            t["hero"],
            t["opening"],
            i,
        ):
            raise ValueError("unverified trial")
        group.append(row)
        if i == REPS - 1:
            yield t, group
            group = []


def main(n):
    ROOT.mkdir(parents=True, exist_ok=True)
    mark = ROOT / "origin.json"
    start = manifest()
    if mark.exists() and json.loads(mark.read_text()) != start:
        raise ValueError("changed generator")
    mark.write_text(encode(start))
    out = []
    with ThreadPoolExecutor(n) as pool:
        for k, rec in enumerate(pool.map(collect, jobs()), 1):
            out.append(rec)
            if k % 256 == 0:
                print(k, flush=True)
    if manifest() != start:
        raise ValueError("source drift")
    (ROOT / "complete.json").write_text(encode({"source": start, "records": out}))
    data = list(gather())
    print(len(data), sum(x["clear"] for t, g in data for x in g), "cleared", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
