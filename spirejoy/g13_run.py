"""Evaluate matched draft mixers on frozen seeds without changing the live assistant."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g7_run import audit
from g9_collect import ROLES, ROOT, TRAIN, digest, read, weights, write
from g10_run import WORK
from g12_build import BIN
from g12_run import TEST as PREVIOUS

OUT = Path("runs/g13")

TEST = [103000000 + b + i for i in range(64) for b in (204000, 763000)]
ARMS = {
    "boost": "boost12",
    "bwin": "bwin12",
    "boff": "boost12",
    "heavy": "heavy13",
    "paired": "paired13",
    "amp": "amp13",
    "aoff": "amp13",
    "up": "paired13",
    "binary": "binary13",
    "off": "paired13",
}
PAIRS = [
    ("paired", "binary"),
    ("amp", "paired"),
    ("amp", "aoff"),
    ("up", "paired"),
    ("amp", "up"),
    ("paired", "off"),
    ("paired", "boost"),
    ("heavy", "boost"),
    ("paired", "heavy"),
    ("boost", "boff"),
    ("boost", "bwin"),
    ("binary", "bwin"),
]
SWITCHES = [("amp", "aoff"), ("up", "paired"), ("paired", "off"), ("boost", "boff")]


def config(k):
    base = ROOT / ARMS[k]
    meta = json.loads((base / "summary.json").read_text())
    file = base / "relation.json"
    if digest(file) != meta["relation"] or meta["actors"] != list(
        map(digest, weights(ARMS[k]))
    ):
        raise ValueError("model drift")
    r = json.loads(file.read_text())
    if k == "up":
        r["gain"] *= 2
    if k in ("off", "boff", "aoff"):
        r["scale"] = r["gain"] = 0.0
    return r


def protocol():
    return {
        "arms": ARMS,
        "panel": TEST,
        "pairs": [list(p) for p in PAIRS],
        "sim": digest(BIN),
        "graph": digest(WORK / "examples/solo.json"),
        "temperature": 1,
        "mode": "greedy",
        "code": digest(Path("g13_run.py")),
    }


def lock(k):
    dst = OUT / k
    dst.mkdir(exist_ok=True, parents=True)
    head = dst / "relation.json"
    write(head, config(k))
    write(
        dst / "lock.json",
        {
            "actors": list(map(digest, weights(ARMS[k]))),
            "head": digest(head),
            "protocol": digest(OUT / "protocol.json"),
        },
    )
    return dst


def play(job):
    k, h, s = job
    dst = OUT / k / f"{h}-{s}.gz"
    head = dst.parent / "relation.json"
    r = json.loads(head.read_text())
    if dst.exists():
        audit(read(dst)[0], r)
        return
    a, b, d = weights(ARMS[k])
    raw = subprocess.check_output(
        [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(head)),
    )
    g = json.loads(raw)
    audit(g, r)
    if g.get("cap") and g["won"]:
        raise ValueError("capped win")
    tmp = dst.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(dst)
    print(k, h, s, g["won"], len(g["picks"]), flush=True)


def main(jobs, arms):
    if (
        len(set(arms)) != len(arms)
        or set(TEST).intersection(TRAIN + PREVIOUS)
        or len(set(TEST)) != len(TEST)
    ):
        raise ValueError("invalid panel")
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "protocol.json", protocol())
    for k in arms:
        lock(k)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(play, [(k, h, s) for s in TEST for k in arms for h in ROLES]))
    for k in arms:
        lock(k)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or ARMS)
