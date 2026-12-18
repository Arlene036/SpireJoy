"""Frozen paired panel for the matched 32x control and directional adapters."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g7_run import audit
from g9_collect import ROLES, ROOT, TRAIN, digest, read, weights, write
from g10_run import BIN, WORK
from g10_run import TEST as PREVIOUS

OUT = Path("runs/g11")
TEST = [101000000 + offset + i for i in range(64) for offset in (143000, 589000)]
ARMS = {
    "joy": "strong10",
    "cut": "strong10",
    "off": "strong10",
    "win": "win11",
    "wcut": "win11",
    "split": "split11",
    "swap": "split11",
    "deep": "deep11",
    "wdeep": "wdeep11",
}
COMPARISONS = [
    "joy-win",
    "cut-wcut",
    "cut-joy",
    "joy-off",
    "cut-off",
    "split-joy",
    "split-swap",
    "deep-split",
    "deep-wdeep",
    "deep-cut",
    "deep-win",
]


def policy(k):
    path = ROOT / ARMS[k]
    f = path / "relation.json"
    if digest(f) != json.loads((path / "summary.json").read_text())["relation"]:
        raise ValueError("adapter checksum")
    r = json.loads(f.read_text())
    if k in ("cut", "wcut", "off"):
        r["gain"] = 0.0
    if k == "off":
        r["scale"] = 0.0
    if k == "swap":
        r["edge"] = [r["edge"][i] for i in (1, 0, 3, 2)]
    return r


def validate(k):
    path = OUT / k
    path.mkdir(exist_ok=True, parents=True)
    write(path / "relation.json", policy(k))
    write(
        path / "lock.json",
        {
            "actors": list(map(digest, weights(ARMS[k]))),
            "sim": digest(BIN),
            "head": digest(path / "relation.json"),
            "starts": TEST,
            "graph": digest(WORK / "examples/solo.json"),
            "T": 1,
        },
    )
    return path


def episode(job):
    k, h, s = job
    path = OUT / k
    f = path / f"{h}-{s}.gz"
    r = json.loads((path / "relation.json").read_text())
    if f.exists():
        audit(read(f)[0], r)
        return
    a, b, d = weights(ARMS[k])
    raw = subprocess.check_output(
        [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
        env=dict(os.environ, SPIRE_RELATION=str(path / "relation.json")),
    )
    g = json.loads(raw)
    audit(g, r)
    if g.get("cap") and g["won"]:
        raise ValueError("capped victory")
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(f)
    print(k, h, s, g["won"], len(g["picks"]), flush=True)


def run(keys, jobs):
    if set(TEST).intersection(TRAIN + PREVIOUS) or len(set(TEST)) != len(TEST):
        raise ValueError("seed overlap")
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate arm")
    OUT.mkdir(exist_ok=True)
    write(
        OUT / "protocol.json",
        {"arms": ARMS, "comparisons": COMPARISONS, "panel": TEST, "sim": digest(BIN)},
    )
    for k in keys:
        validate(k)
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(episode, [(k, h, s) for s in TEST for k in keys for h in ROLES]))
    for k in keys:
        validate(k)


if __name__ == "__main__":
    run(sys.argv[2:] or tuple(ARMS), int(sys.argv[1]))
