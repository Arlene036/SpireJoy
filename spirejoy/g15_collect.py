"""Collect fresh natural actions and four paired continuations of every legal option."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g7_build import replace
from g8_data import mix
from g14_accel import BUILD
from g14_collect import EPS, ROLES, ROOT, WORK, digest, read, verify, weights, write

OUT = Path("runs/g15")
DATA = OUT / "natural"
HEAD = OUT / "initial.json"
START = "split14"
TRAIN = list(range(105017000, 105017064))
TEST = list(range(105303000, 105303500)) + list(range(105901000, 105901500))
SOURCE = BUILD / "examples/paired15.rs"
BIN = BUILD / "target/release/examples/paired15"
REPS = 4


def build():
    src = replace(
        (WORK / "examples/cover9.rs").read_text(),
        [
            (
                "net.forward_with_relations(row, &residual, scale)",
                "net.forward_with_relations(row, &residual, scale, &[], &[[0.;256];4], 0.)",
            ),
            ("_ => 0..2,", f"_ => 0..{REPS},"),
            ("if scale != 0.", "assert_eq!(scale,0.); if scale != 0."),
        ],
    )
    SOURCE.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", SOURCE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "paired15",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def plan():
    if set(TRAIN) & set(TEST) or digest(WORK / "examples/solo.json") != digest(
        BUILD / "examples/solo.json"
    ):
        raise ValueError("sample or mapping drift")
    return {
        "train": TRAIN,
        "test": TEST,
        "reps": REPS,
        "parent": START,
        "temperature": 1.5,
        "epsilon": EPS,
        "head": digest(HEAD),
        "graph": digest(BUILD / "examples/solo.json"),
        "sampler": digest(BIN),
        "source": digest(SOURCE),
        "script": digest(Path(__file__)),
        "state": digest(ROOT / START / "joint.pt"),
        "actor": list(map(digest, weights(START))),
    }


def select(g, h, s):
    # One contest where a supported alternative has low prior, one random menu.
    scores = {}
    for p, (i, _, _, raw, x, z) in zip(g["picks"], g["kg"], strict=True):
        if p[-1] != i or raw != z:
            raise ValueError("nonzero influence at initialization")
        if len(z) < 2:
            continue
        scores[i] = max(
            [
                0.0,
                *[
                    max(v[0], v[4]) * (1 - np.exp(prob))
                    for v, prob, (kind, _) in zip(x, mix(z, 0), p[2], strict=True)
                    if kind == 17
                ],
            ]
        )
    if not scores:
        return []
    first = max(scores, key=scores.get)
    del scores[first]
    if not scores:
        return [first]
    other = np.random.default_rng([s, ROLES.index(h), 15]).choice(list(scores))
    return [first, int(other)]


def groups(g, lines, indices):
    groups = {i: [] for i in indices}
    for b in lines:
        groups[b["fork"][0]].append(b)
    for i, seq in groups.items():
        p = next(p for p in g["picks"] if p[-1] == i)
        n = len(p[2])
        if [b["fork"] for b in seq] != [
            [i, p[0], r, k, n] for r in range(REPS) for k in range(n)
        ] or any(b.get("cap") for b in seq):
            raise ValueError("incomplete support")
        verify(g, seq[: 2 * n])
    return groups


def collect(job):
    h, s = job
    f = DATA / f"{h}-{s}.gz"
    b = f.with_suffix(".bin")
    tmp = b.with_suffix(".pending")
    a, c, d = weights(START)

    def simulate(indices):
        return subprocess.check_output(
            [BIN, a, c, h, str(s), "trace-cal", tmp, "--draft", d],
            env=dict(
                os.environ,
                SPIRE_RELATION=str(HEAD),
                SPIRE_ROOTS=json.dumps(indices),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )

    if not (b.exists() and f.exists()):
        g = json.loads(simulate([]))
        before = digest(tmp)
        indices = select(g, h, s)
        raw = simulate(indices)
        main, *lines = map(json.loads, raw.splitlines())
        if g != main or digest(tmp) != before or not indices or g.get("cap"):
            raise ValueError("parent not reproduced")
        groups(g, lines, indices)
        tmp.replace(b)
        tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
        tmp.replace(f)
    g, *lines = read(f)
    groups(g, lines, select(g, h, s))
    print(h, s, g["won"], len(lines), flush=True)
    return [digest(f), digest(b)]


def main(jobs):
    DATA.mkdir(parents=True, exist_ok=True)
    write(HEAD, {"scale": 0.0, "rotate": False})
    write(OUT / "sampling.json", plan())
    keys = [(h, s) for s in TRAIN for h in ROLES]
    with ThreadPoolExecutor(jobs) as pool:
        values = list(pool.map(collect, keys))
    write(OUT / "sampling.json", plan())
    write(
        OUT / "inputs.json",
        dict(zip([f"{h}-{s}" for h, s in keys], values, strict=True)),
    )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        main(int(sys.argv[1]))
