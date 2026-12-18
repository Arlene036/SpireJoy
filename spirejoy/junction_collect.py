"""All-option training forks from the same parent and public states as Weave.

The act and menu ordinal are fixed before a run. No lookahead, card information,
low-support filter or selection by outcome. Three policy streams train a menu
contrast. A fourth is reserved for checking it on the same environment opening.
"""

import argparse
import json
import subprocess
from collections import Counter
from pathlib import Path

from axis_rollout import OPENINGS, actors
from horizon_collect import WORK
from relay_cache import manifest, paths
from v9_collect import ROLES, collect, digest, read

ROOT = Path("runs/junction")
SOURCE = WORK / "examples/flux_observer.rs"
PIN = "84b01e95ca192caf57dd8c4994c009ff12b1154c9f416e38c07318321e2b1ff1"
PROGRAM = WORK / "target/release/examples/junction"
TRIALS = 4
TRAIN_REPS = 3
PER_CELL = 12
OUT = ROOT / "branches"


def build():
    if digest(SOURCE) != PIN:
        raise ValueError("build the pinned flux observer first")
    src = SOURCE.read_text()
    for a, b in [
        (
            'assert!(path.first.is_none() && mode == "train");',
            'assert!(mode == "sweep");',
        ),
        ('"sweep" => 0..1,', f'"sweep" => 0..{TRIALS},'),
        ("if natural { [usize::MAX; 2] } else { [4; 2] }", "[usize::MAX; 2]"),
    ]:
        if src.count(a) != 1:
            raise ValueError("wrong collector")
        src = src.replace(a, b)
    dest = WORK / "examples/junction.rs"
    dest.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", dest], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "junction",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def locate(picks, j):
    act = 1 + j % 3
    left = j // 3 % 4
    for a, _, opts, _, idx in picks:
        if a == act and len(opts) > 1:
            if left == 0:
                return idx
            left -= 1
    return None


def schedule():
    manifest("binary")
    counts = Counter()
    plan = {}
    for j, s in enumerate(OPENINGS):
        for role in ROLES:
            cell = role, j % 3 + 1
            if counts[cell] == PER_CELL:
                continue
            (g,) = read(paths("binary", role, s)[0][0])
            i = locate(g["picks"], j)
            if i is not None:
                counts[cell] += 1
                plan[f"{role}-{s}"] = i
        if len(plan) == len(ROLES) * 3 * PER_CELL:
            return plan
    raise ValueError("insufficient eligible states")


def validate():
    plan = schedule()
    if json.loads((OUT / "roots.json").read_text()) != plan or json.loads(
        (OUT / "config.json").read_text()
    ) != ["sweep", *map(digest, [PROGRAM, *actors("binary")]), list(OPENINGS)]:
        raise ValueError("changed schedule or parent")
    return plan


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--jobs", type=int, default=6)
    opts = cli.parse_args()
    if opts.build:
        build()
    b, c, d = actors("binary")
    plan = schedule()
    print("scheduled", len(plan), flush=True)
    collect(
        OUT,
        [b, c],
        OPENINGS,
        "sweep",
        opts.jobs,
        roots=plan,
        actor=PROGRAM,
        sparse=True,
        draft=d,
    )
    validate()
