"""Matched policy improvement. Only the combat executor after the fork differs in a pair."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from g17_collect import (
    HEAD,
    ROLES,
    START,
    WEIGHT,
    choose,
    digest,
    read,
    verify,
    weights,
    write,
)
from g17_fit import model, validated
from g17_refresh import BIN, SRC
from g17_run import TEST as PREVIOUS_TEST
from g17_run import TRAIN as PREVIOUS_TRAIN

OUT = Path("runs/g18")
TRAIN = list(range(108017000, 108017064))
TEST = list(range(108303000, 108303500)) + list(range(108901000, 108901500))
EXTRA = TEST[:64] + TEST[500:564]
# A shared prefix worker emits both Joy treatments. Only use the old
# combat actor on the two non-factual continuations of the stale arm.
ARMS = {"guide": ("guide", "guide"), "stale": ("guide", START), "win": ("win", "win")}


def combat(key):
    return weights(model(key) if key != START else START)[1]


def plan():
    if len(set(TRAIN + TEST)) != len(TRAIN + TEST) or set(TRAIN + TEST) & set(
        PREVIOUS_TEST + PREVIOUS_TRAIN
    ):
        raise ValueError("overlap")
    for k in ("guide", "win"):
        validated(k)
    return {
        "train": TRAIN,
        "test": TEST,
        "arms": {k: list(v) for k, v in ARMS.items()},
        "sampler": digest(BIN),
        "source": digest(SRC),
        "code": digest(Path(__file__)),
        "selector": digest(Path("g17_collect.py")),
        "head": digest(HEAD),
        "weight": WEIGHT,
        "prefix": list(map(digest, weights(START))),
        "combat": {k: digest(combat(k)) for k in ("guide", "win", START)},
    }


def sample(job):
    k, h, s = job
    pre, post = ARMS[k]
    tag = f"{h}-{s}"
    dest = OUT / k
    path = dest / (tag + ".gz")
    cache = path.with_suffix(".bin")
    if not path.exists():
        a, _, d = weights(START)
        with TemporaryDirectory(dir=dest) as td:

            def run(name, idx, after):
                rows = Path(td) / name
                cmd = [BIN, a, combat(pre), h, str(s), "trace-cal", rows, "--draft", d]
                if after is not None:
                    cmd.extend(["--after", a, combat(after), d])
                raw = subprocess.check_output(
                    cmd,
                    env=dict(
                        os.environ,
                        SPIRE_ROOTS=json.dumps(idx),
                        SPIRE_RELATION=str(HEAD),
                        VECLIB_MAXIMUM_THREADS="1",
                    ),
                )
                return raw, rows

            if k == "stale":
                prev = OUT / "guide" / path.name
                g = read(prev)[0]
                prefix = prev.with_suffix(".bin")
            else:
                natural, prefix = run("prefix", [], None)
                (g,) = map(json.loads, natural.splitlines())
            roots = choose(g, h, s)
            raw, rows = run("branch", roots, post)
            copy, *lines = map(json.loads, raw.splitlines())
            if g != copy or digest(prefix) != digest(rows):
                raise ValueError("nonidentical prefix")
            verify(copy, lines, roots)
            tmp = Path(td) / "trajectory.gz"
            tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
            rows.replace(cache)
            Path(str(rows) + ".tail").replace(path.with_suffix(".tail"))
            tmp.replace(path)
    g, *lines = read(path)
    verify(g, lines, choose(g, h, s))
    if k == "stale":
        ref = OUT / "guide" / path.name
        if read(ref)[0] != g or digest(ref.with_suffix(".bin")) != digest(cache):
            raise ValueError("prefix swap")
    print(k, h, s, len(lines), flush=True)
    return [digest(f) for f in (path, cache, path.with_suffix(".tail"))]


def run(n):
    OUT.mkdir(exist_ok=True)
    spec = plan()
    lock = OUT / "plan.json"
    if lock.exists() and json.loads(lock.read_text()) != spec:
        raise ValueError("changed design")
    write(lock, spec)
    with ThreadPoolExecutor(n) as pool:
        for k in ARMS:
            (OUT / k).mkdir(exist_ok=True)
            jobs = [(k, h, s) for s in TRAIN for h in ROLES]
            hashes = list(pool.map(sample, jobs))
            write(
                OUT / k / "inputs.json",
                dict(zip([f"{h}-{s}" for _, h, s in jobs], hashes, strict=True)),
            )


if __name__ == "__main__":
    run(int(sys.argv[1]))
