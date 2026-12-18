"""Sealed evaluation panel. A separate accelerator build never changes training."""

import gzip
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g6_run import graph
from g7_run import audit
from g15_build import BIN, SOURCE
from g15_collect import OUT, ROLES, ROOT, TEST, digest, plan, read, weights, write
from g15_fit import CONFIG as BASE
from g15_high import ADDED
from joy17_rewards import check as scorer

CONFIG = {**BASE, **ADDED}
ARMS = {
    "boostOff": "boost15",
    **{k: k + "15" for k in CONFIG},
    "off": "guide15",
    "double": "guide15",
    "learned": "guide15",
    "prior": "guide15",
}
PRIMARY = ("guide", "win", "off", "zero")
EXTRA = TEST[:64] + TEST[500:564]
PAIRS = [
    ("guide", "win"),
    ("guide", "off"),
    ("guide", "zero"),
    ("off", "zero"),
    ("guide", "weak"),
    ("boost", "guide"),
    ("boost", "boostW"),
    ("boost", "boostOff"),
    ("boostOff", "zero"),
    ("double", "guide"),
    ("double", "off"),
    ("guide", "previous"),
    ("guide", "learned"),
    ("guide", "prior"),
    ("learned", "off"),
    ("prior", "off"),
]


def starts(k):
    return TEST if k in PRIMARY else EXTRA


def config(k):
    base = ROOT / ARMS[k]
    file = base / "relation.json"
    if digest(file) != json.loads((base / "summary.json").read_text())["relation"]:
        raise ValueError("stale graph head")
    r = json.loads(file.read_text())
    if k == "double":
        r["lambda"] *= 2.0
    if k == "learned":
        r["lambda"] = 0.0
    if k in ("off", "boostOff"):
        r["scale"] = r["gain"] = r["lambda"] = 0.0
    if k == "prior":
        for f in ("projection", "edge", "gate", "mixer"):
            r[f] = np.zeros_like(r[f]).tolist()
    return r


def protocol():
    if json.loads((OUT / "sampling.json").read_text()) != plan():
        raise ValueError("sampling drift")
    return {
        "arms": ARMS,
        "panel": TEST,
        "subset": EXTRA,
        "sim": digest(BIN),
        "decode": digest(SOURCE),
        "pairs": [list(p) for p in PAIRS],
        "mode": "greedy",
        "stress": digest(Path("g15_high.py")),
        "sampling": digest(OUT / "sampling.json"),
        "source": digest(Path(__file__)),
        "primary": list(PRIMARY),
        "scorer": scorer(),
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
    targets = graph()["targets"]
    for p, (_, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
        if p[2][np.argmax(raw)][0] != p[2][p[3]][0] or max(raw) != max(z):
            raise ValueError("changed take decision")
        for a, b, o in zip(z, raw, p[2], strict=True):
            if (o[0] != 17 or str(o[1]) not in targets) and a != b:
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
        if ARMS[k] in ("boost15", "boostW15"):
            for _ in range(300):
                if (ROOT / ARMS[k] / "summary.json").exists():
                    break
                time.sleep(2)
    for k in arms:
        lock(k)
    with ThreadPoolExecutor(jobs) as pool:
        list(
            pool.map(
                play,
                [
                    (k, h, s)
                    for s in dict.fromkeys(EXTRA + TEST)
                    for k in arms
                    if s in starts(k)
                    for h in ROLES
                ],
            )
        )
    for k in arms:
        lock(k)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:] or ARMS)
