"""Separate the training intervention from removing or scaling it at inference."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from g7_run import audit
from g9_collect import ROLES, TRAIN, digest, read, weights, write
from g10_run import ARMS, BIN, KEYS, OUT, TEST, WORK, policy

COMPARISONS = [
    "early-binary",
    "early-late",
    "early-cut",
    "early-off",
    "strong-early",
    "strong-late",
    "strong-strongcut",
    "strong-strongoff",
    "strong-boost",
    "boost-early",
    "late-win",
    "binary-win",
    "early-win",
    "strong-win",
]


def validate(k):
    path = OUT / k
    path.mkdir(exist_ok=True)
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
        raise ValueError("cap")
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
    tmp.replace(f)
    print(k, h, s, g["won"], len(g["picks"]), flush=True)


def run(keys, jobs):
    if set(TEST) & set(TRAIN) or len(TEST) != len(set(TEST)):
        raise ValueError("leakage")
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
    run(sys.argv[2:] or KEYS, int(sys.argv[1]))
