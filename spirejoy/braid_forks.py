"""Paired full continuations at early menus, selected independently of the offers."""

import argparse
import gzip
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from canopy_trial import DEV
from v9_collect import ROLES, digest, read
from wake_eval import actors, check
from wake_observe import WORK

ROOT = Path("runs/braid-plus")
BINARY = WORK / "target/release/examples/braid_fork"
PANEL = list(DEV)[:12]


def build():
    src = WORK / "examples/wake.rs"
    if (
        digest(src)
        != "cc8b9cb66fc2b650aa0bd7ba0ac9d41da56fd5444b61c734cb7fe7d71928995d"
    ):
        raise ValueError("need pinned wake observer")
    code = src.read_text()
    for old, new in [
        (
            'if mode == "eval" || mode == "panel"',
            'if mode == "eval" || mode == "panel" || mode == "sweep"',
        ),
        (
            'let save_moves = mode == "moves";',
            'assert_eq!(mode, "sweep"); DETAIL.set(true); let save_moves = false;',
        ),
        ('save_moves || matches!(mode, "train" | "sweep" | "panel")', "save_moves"),
        ('states: if matches!(mode, "train" | "sweep")', "states: if save_moves"),
    ]:
        if code.count(old) != 1:
            raise ValueError(old)
        code = code.replace(old, new)
    out = WORK / "examples/braid_fork.rs"
    out.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", out], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "braid_fork",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def choose(game, key):
    # Uniform over standard act I reward menus, no ranking by continuation.
    options = [
        p
        for p in game["picks"]
        if p[0] == 1 and [i for i, _ in p[2]] == [17, 17, 17, 18]
    ]
    return options[int(sha256(key.encode()).hexdigest(), 16) % len(options)]


def validate(rows, parent, menu, label):
    n, *children = rows
    if n != parent or len(children) != 4:
        raise ValueError("different prefix or menu width")
    act, _, _, chosen, idx = menu
    for a, g in enumerate(children):
        if g["fork"] != [idx, act, 0, a, 4] or g["start"] != rows[a]["end"]:
            raise ValueError("intervention order")
        if (
            label == "binary"
            and a == chosen
            and any(g[k] != n[k] for k in ("deck", "won", "floor", "bosses"))
        ):
            raise ValueError("baseline replay differs")
    return children


def panel(label, jobs=0):
    prefix = actors("binary")
    if label in ("braid", "build", "combat"):
        from braid_fit import validate as verify
        from soft_fit import actor_files

        verify()
        build_net, combat_net, draft_net = actor_files(ROOT / "braid")
        suffix = [
            build_net if label != "combat" else prefix[0],
            combat_net if label != "build" else prefix[1],
            draft_net if label != "combat" else prefix[2],
        ]
    else:
        suffix = actors(label)
    src = check("binary")
    folder = ROOT / ("fork-" + label)
    folder.mkdir(exist_ok=True, parents=True)
    config = list(map(digest, [BINARY, *prefix, *suffix]))

    def run(key):
        (parent,) = read(src / (key + ".gz"))
        menu = choose(parent, key)
        role, seed = key.split("-")
        dest = folder / (key + ".gz")
        tag = [key, config, menu]
        if not dest.exists() and jobs:
            cmd = [
                BINARY,
                *prefix[:2],
                role,
                seed,
                "sweep",
                "-",
                str(menu[-1]),
                "--draft",
                prefix[2],
                "--after",
                *suffix,
            ]
            buf = subprocess.check_output(cmd)
            rows = [json.loads(line) for line in buf.splitlines()]
            validate(rows, parent, menu, label)
            tmp = dest.with_suffix(".tmp")
            tmp.write_bytes(
                gzip.compress(json.dumps(tag).encode() + b"\n" + buf, mtime=0)
            )
            tmp.replace(dest)
            print("verified", label, key, menu[1], flush=True)
        stamp, *rows = read(dest)
        if stamp != tag:
            raise ValueError("changed actors")
        return key, menu, validate(rows, parent, menu, label)

    with ThreadPoolExecutor(jobs or 1) as pool:
        return list(pool.map(run, [f"{h}-{s}" for s in PANEL for h in ROLES]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("label", choices=["binary", "braid", "build", "combat"])
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--jobs", type=int, default=4)
    args = cli.parse_args()
    if args.build:
        build()
    print("menus", len(panel(args.label, args.jobs)))
