"""New on-policy rollouts with no graph perturbation at initialization."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g8_collect import (
    EPS,
    PACKAGE,
    ROLES,
    ROOT,
    SIM,
    WORK,
    digest,
    read,
    verify,
    weights,
    write,
)
from g9_collect import SIM as MORE
from g9_collect import split

OUT = Path("runs/g14")
DATA = OUT / "natural"
EXTRA = OUT / "forks"
START = "paired13"
TRAIN = list(range(104018000, 104018064))
TEST = [104000000 + b + i for i in range(64) for b in (351000, 869000)]
HEAD = OUT / "initial.json"


def protocol():
    if len(set(TRAIN + TEST)) != len(TRAIN + TEST):
        raise ValueError("training and evaluation overlap")
    return {
        "train": TRAIN,
        "test": TEST,
        "temperature": 1.5,
        "uniform": EPS,
        "graph": digest(WORK / "examples/solo.json"),
        "parent": START,
        "sampler": digest(SIM),
        "extra": digest(MORE),
        "reward": digest(PACKAGE),
        "actors": list(map(digest, weights(START))),
        "head": digest(HEAD),
        "state": digest(ROOT / START / "joint.pt"),
        "plan": digest(Path(__file__)),
    }


def select(g, exclude):
    """Add one confident but challenged menu, and one close contest, independent of rewards."""
    pool = {}
    for p, q in zip(g["picks"], g["kg"], strict=True):
        idx, _, _, raw, x, z = q
        if idx != p[-1] or z != raw:
            raise ValueError("nonzero initial graph influence")
        if len(z) < 2 or idx == exclude:
            continue
        cards = [i for i, opt in enumerate(p[2]) if opt[0] == 17]
        if len(cards) < 2:
            continue
        gap = max(z) - sorted(z)[-2]
        # A low-prior card with strong support. Every alternative receives equal trials.
        challenge = max(
            min(1.0, (max(z) - z[i]) / 6) * max(x[i][0], x[i][4]) for i in cards
        )
        pool[idx] = (challenge, gap)
    if not pool:
        return []
    first = max(pool, key=lambda i: (pool[i][0], -i))
    del pool[first]
    if not pool:
        return [first]
    second = min(pool, key=lambda i: (pool[i][1], i))
    return sorted([first, second])


def collect(job):
    h, s = job
    f = DATA / f"{h}-{s}.gz"
    b = f.with_suffix(".bin")
    tmp = b.with_suffix(".pending")
    a, c, d = weights(START)
    args = [a, c, h, str(s), "trace-cal", tmp, "--draft", d]
    env = dict(os.environ, SPIRE_RELATION=str(HEAD))
    if not (f.is_file() and b.is_file()):
        raw = subprocess.check_output([SIM, *args], env=env)
        game, *branches = map(json.loads, raw.splitlines())
        verify(game, branches)
        tmp.replace(b)
        tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
        tmp.replace(f)
    game, *branches = read(f)
    verify(game, branches)
    roots = select(game, branches[0]["fork"][0] if branches else -1)
    out = EXTRA / f.name
    if not out.is_file():
        raw = subprocess.check_output(
            [MORE, *args], env=dict(env, SPIRE_ROOTS=json.dumps(roots))
        )
        initial, *lines = raw.splitlines()
        if json.loads(initial) != game or digest(tmp) != digest(b):
            raise ValueError("trajectory drift")
        split(game, list(map(json.loads, lines)), roots)
        tmp.write_bytes(
            gzip.compress(
                b"".join(row + b"\n" for row in lines), compresslevel=2, mtime=0
            )
        )
        tmp.replace(out)
        print(h, s, game["won"], len(branches) + len(lines), flush=True)
    split(game, read(out), roots)
    return [digest(t) for t in (f, b, out)]


def main(jobs):
    for p in (DATA, EXTRA):
        p.mkdir(parents=True, exist_ok=True)
    write(HEAD, {"rotate": False, "scale": 0.0})
    write(OUT / "sampling.json", protocol())
    keys = [(h, s) for s in TRAIN for h in ROLES]
    with ThreadPoolExecutor(jobs) as pool:
        files = list(pool.map(collect, keys))
    write(OUT / "sampling.json", protocol())
    write(
        OUT / "inputs.json",
        dict(zip([f"{h}-{s}" for h, s in keys], files, strict=True)),
    )


if __name__ == "__main__":
    main(int(sys.argv[1]))
