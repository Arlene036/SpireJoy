"""Paired rollout labels from real legal menus, with no graph bias in the actor."""

import argparse
import gzip
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from joy15_probe import replace
from kg_build import BUILD, CHECKED
from kg_run import ROLES, TRAIN, check, digest, read, weights, write

ROOT = Path("runs/g4")
FORK = CHECKED.with_name("g4fork")
DIR = ROOT / "fork"
REPS = 2


def build():
    src = (BUILD / "examples/checked.rs").read_text()
    # With K disabled the acquisition order is irrelevant to the frozen policy.
    # Do not use any of the suffix rows as PPO samples.
    src = replace(
        src,
        [
            (
                'args.len() == 8 && args[5] == "sweep"',
                'args.len() == 8 && args[5] == "trace-cal"',
            ),
            ("_ => 0..4,", f"_ => 0..{REPS},"),
            (
                'let save_moves = mode == "moves" || mode == "trace-cal";',
                'let save_moves = mode == "moves";',
            ),
        ],
    )
    path = BUILD / "examples/g4fork.rs"
    path.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "g4fork",
            "-j",
            "4",
        ],
        cwd=BUILD,
        check=True,
    )


def choose(h, s, g):
    # Stratify the requested act without looking at any candidate identity.
    group = (s - TRAIN.start) % 3 + 1
    menus = [p for p in g["picks"] if len(p[2]) >= 2]
    menus = [p for p in menus if p[0] == group] or menus
    return menus[np.random.default_rng([1211, s, ROLES.index(h)]).integers(len(menus))]


def verified(g, menu, records):
    root, *suffix = records
    if root != g:
        raise ValueError("unmatched natural trajectory")
    act, _, opts, _, idx = menu
    expected = [
        [idx, act, j, a, len(opts)] for j in range(REPS) for a in range(len(opts))
    ]
    if [q["fork"] for q in suffix] != expected:
        raise ValueError("missing continuation")
    return suffix


def signature():
    return {
        "sim": digest(FORK),
        "params": list(map(digest, weights("parent"))),
        "reps": REPS,
        "starts": list(TRAIN),
        "sampler": digest(Path(__file__)),
    }


def collect(jobs):
    DIR.mkdir(parents=True, exist_ok=True)
    write(DIR / "config.json", signature())
    base = check("parent", 0, True)
    a, b, d = weights("parent")

    def one(row):
        h, s = row
        name = f"{h}-{s}.gz"
        (g,) = read(base / name)
        menu = choose(h, s, g)
        out = DIR / name
        if not out.exists():
            raw = subprocess.check_output(
                [FORK, a, b, h, str(s), "trace-cal", "-", str(menu[-1]), "--draft", d],
                env=dict(os.environ, SPIRE_K="0"),
            )
            tmp = out.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(raw, compresslevel=1, mtime=0))
            verified(g, menu, read(tmp))
            tmp.replace(out)
        ys = verified(g, menu, read(out))
        print(h, s, menu[0], menu[1], len(ys), sum(q["won"] for q in ys), flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(one, [(h, s) for s in TRAIN for h in ROLES]))
    print("verified", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=11)
    args = cli.parse_args()
    build()
    collect(args.jobs)
