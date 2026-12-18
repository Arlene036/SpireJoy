"""Sealed evaluation panel. A separate accelerator build never changes training."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g7_run import audit
from g14_accel import BIN, REPLAY, RESULT
from g14_collect import (
    OUT,
    ROLES,
    ROOT,
    START,
    TEST,
    digest,
    read,
    weights,
    write,
)
from g14_collect import protocol as sampler
from g14_fit import CONFIG

ARMS = {
    **{k: k + "14" for k in CONFIG},
    "off": "split14",
    "up": "split14",
    "soff": "strong14",
    "parent": START,
}
PAIRS = [
    ("split", "win"),
    ("split", "off"),
    ("split", "flat"),
    ("split", "zero"),
    ("split", "parent"),
    ("strong", "strongW"),
    ("strong", "soff"),
    ("strong", "split"),
    ("strong", "up"),
    ("up", "split"),
    ("up", "off"),
    ("off", "zero"),
]
SWITCHES = [("split", "off"), ("strong", "soff"), ("up", "off"), ("up", "split")]


def config(k):
    base = ROOT / ARMS[k]
    file = base / "relation.json"
    if digest(file) != json.loads((base / "summary.json").read_text())["relation"]:
        raise ValueError("stale graph head")
    r = json.loads(file.read_text())
    if k == "up":
        r["conditional"] = 4.0
    elif k in ("off", "soff"):
        r["scale"] = r["gain"] = 0.0
    return r


def protocol():
    data = json.loads(RESULT.read_text())
    if (
        data["sim"] != digest(BIN)
        or data["fork"] != digest(REPLAY)
        or data["source"] != digest(Path("g14_accel.py"))
        or len(data["rows"]) != 12
        or json.loads((OUT / "sampling.json").read_text()) != sampler()
    ):
        raise ValueError("accelerator or sampling drift")
    return {
        "arms": ARMS,
        "panel": TEST,
        "sim": data["sim"],
        "pairs": [list(p) for p in PAIRS],
        "mode": "greedy",
        "sampling": digest(OUT / "sampling.json"),
        "backend": digest(RESULT),
        "source": digest(Path(__file__)),
        "primary": [
            "split-win",
            "split-off",
            "split-zero",
            "split-flat",
            "strong-strongW",
            "strong-soff",
        ],
    }


def lock(k):
    d = OUT / k
    d.mkdir(exist_ok=True)
    file = d / "relation.json"
    write(file, config(k))
    write(
        d / "lock.json",
        {
            "actors": list(map(digest, weights(ARMS[k]))),
            "head": digest(file),
            "plan": digest(OUT / "protocol.json"),
        },
    )
    return d


def check(g, r):
    audit(g, r)
    if g.get("cap") and g["won"]:
        raise ValueError("capped win")
    if r.get("conditional") is None:
        return
    for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
        if p[2][np.argmax(raw)][0] != p[2][p[3]][0] or max(raw) != max(z):
            raise ValueError("changed take decision")
        for a, b, o, row in zip(z, raw, p[2], x, strict=True):
            if (o[0] != 17 or not any(row)) and a != b:
                raise ValueError("unsupported adjustment")


def play(job):
    k, h, s = job
    dst = OUT / k / f"{h}-{s}.gz"
    head = dst.parent / "relation.json"
    r = json.loads(head.read_text())
    if dst.is_file():
        check(read(dst)[0], r)
        return
    a, b, d = weights(ARMS[k])
    raw = subprocess.check_output(
        [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(head), VECLIB_MAXIMUM_THREADS="1"),
    )
    g = json.loads(raw)
    check(g, r)
    tmp = dst.with_suffix(".pending")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(dst)
    print(k, h, s, g["won"], len(g["picks"]), flush=True)


def main(jobs, arms):
    if not set(arms) <= ARMS.keys() or len(set(arms)) != len(arms):
        raise ValueError("bad arm list")
    write(OUT / "protocol.json", protocol())
    for k in arms:
        lock(k)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(play, [(k, h, s) for s in TEST for k in arms for h in ROLES]))
    for k in arms:
        lock(k)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or ARMS)
