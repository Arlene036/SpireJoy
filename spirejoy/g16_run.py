"""Predeclared matched evaluation on held-out starts. No current game files."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g15_collect import ROLES, ROOT, TRAIN, digest, read, weights, write
from g15_collect import TEST as PREVIOUS
from g15_run import BIN, SOURCE, check, scorer
from g16_collect import OUT
from g16_collect import protocol as sampling
from g16_fit import CONFIG, actor, verified

TEST = list(range(106303000, 106303500)) + list(range(106901000, 106901500))
EXTRA = TEST[:64] + TEST[500:564]
PRIMARY = ("guide", "win", "off", "standard")
ARMS = {
    **{k: actor(k) for k in CONFIG},
    "off": actor("guide"),
    "strongOff": actor("strong"),
    "standard": "guide15",
    "standardOff": "guide15",
    "zero": "zero15",
    "baselineStrong": "boost15",
}
PAIRS = [
    ("guide", "win"),
    ("guide", "off"),
    ("guide", "standard"),
    ("off", "standardOff"),
    ("internal", "zero"),
    ("guide", "internal"),
    ("off", "internal"),
    ("guide", "uniform"),
    ("dual", "guide"),
    ("dual", "heat"),
    ("heat", "standard"),
    ("strong", "baselineStrong"),
    ("strong", "guide"),
    ("strong", "strongOff"),
    ("strongOff", "off"),
    ("strongOff", "zero"),
]


def starts(k):
    return TEST if k in PRIMARY else EXTRA


def config(k):
    base = ROOT / ARMS[k]
    path = base / "relation.json"
    summary = json.loads((base / "summary.json").read_text())
    if (
        digest(path) != summary["relation"]
        or list(map(digest, weights(ARMS[k]))) != summary["actors"]
    ):
        raise ValueError("actor drift")
    r = json.loads(path.read_text())
    if k in ("off", "standardOff", "strongOff"):
        r["lambda"] = r["gain"] = r["scale"] = 0.0
    return r


def protocol():
    if set(TRAIN + PREVIOUS) & set(TEST) or len(set(TEST)) != 1000:
        raise ValueError("seed overlap")
    return {
        "arms": ARMS,
        "panel": TEST,
        "subset": EXTRA,
        "primary": list(PRIMARY),
        "pairs": [list(c) for c in PAIRS],
        "sim": digest(BIN),
        "source": digest(SOURCE),
        "runner": digest(Path(__file__)),
        "reward": scorer(),
        "training": {k: list(v) for k, v in CONFIG.items()},
        "collection": sampling(),
        "mode": "greedy",
    }


def lock(k):
    folder = OUT / "test" / k
    folder.mkdir(parents=True, exist_ok=True)
    if k in CONFIG:
        verified(k)
    p = folder / "relation.json"
    write(p, config(k))
    write(
        folder / "lock.json",
        {
            "actor": digest(ROOT / ARMS[k] / "summary.json"),
            "relation": digest(p),
            "plan": digest(OUT / "protocol.json"),
        },
    )
    return folder


def play(job):
    k, h, s = job
    f = OUT / "test" / k / f"{h}-{s}.gz"
    head = f.parent / "relation.json"
    r = json.loads(head.read_text())
    if f.is_file():
        check(read(f)[0], r)
        return
    a, c, d = weights(ARMS[k])
    raw = subprocess.check_output(
        [BIN, a, c, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(head), VECLIB_MAXIMUM_THREADS="1"),
    )
    g = json.loads(raw)
    check(g, r)
    tmp = f.with_suffix(".pending")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(f)
    print(k, h, s, g["won"], len(g["picks"]), flush=True)


def main(jobs, arms):
    if not set(arms) <= ARMS.keys() or len(set(arms)) != len(arms):
        raise ValueError("invalid arm list")
    write(OUT / "protocol.json", protocol())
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
