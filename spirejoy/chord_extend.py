"""Equal-budget, card-blind follow-up to the all-option simulator sweep."""

import argparse
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np

from axis_rollout import OPENINGS, actors
from flux_observe import original
from horizon_collect import WORK
from junction_collect import TRIALS
from junction_data import FIT, load, targets, write
from loom_reward import Loom
from prism_cache import stream
from prism_forks import audit_trajectory
from relay_cache import paths, wait_for
from v9_collect import ROLES, collect, digest, read
from v9_data import decode

ROOT = Path("runs/chord")
OUT = ROOT / "branches"
PROGRAM = WORK / "target/release/examples/chord"
SOURCE = WORK / "examples/junction.rs"
PIN = "75a6c4c0fff5e9d7f0053d6a9f2a7f622f65964612bfa696d4b6b0dda09f25c5"
EXTRA = 4
HOLD = 2
COUNT = 3
NEW = ROOT / "extra.json"
CHECK = ROOT / "held.json"


def priority(m):
    # Training win indicators only. Variance of matched differences is
    # zero when the whole menu wins or loses together on each stream.
    w = np.asarray(m["outcomes"], float)[:, :, 0]
    if w.shape != (3, m["n"]) or not np.isin(w, [0, 1]).all() or m["n"] < 2:
        raise ValueError("invalid collection history")
    delta = w[:, :, None] - w[:, None, :]
    return float(delta.var(0)[np.triu_indices(m["n"], 1)].mean())


def schedule(menus):
    selected = {}
    for hero in ROLES:
        for act in range(1, 4):
            group = [
                m for m in menus if m["act"] == act and m["key"].startswith(hero + "-")
            ]
            for m in sorted(group, key=lambda x: (-priority(x), x["key"]))[:COUNT]:
                selected[m["key"]] = m["idx"]
    if len(selected) != COUNT * len(ROLES) * 3:
        raise ValueError("duplicate or missing cell")
    return selected


def build():
    if digest(SOURCE) != PIN or TRIALS != 4:
        raise ValueError("unexpected replay harness")
    src = SOURCE.read_text()
    needle = '"sweep" => 0..4,'
    if src.count(needle) != 1:
        raise ValueError("wrong stream range")
    code = src.replace(
        needle,
        """ "sweep" => {
            for _ in 0..4 {next(&mut streams);}
            4..END
        },""".replace("END", str(TRIALS + EXTRA + HOLD)),
    )
    dest = WORK / "examples/chord.rs"
    dest.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", dest], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "chord",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def audit(m):
    key = m["key"]
    role, s = key.split("-")
    seed = int(s)
    log = OUT / (key + ".gz")
    g, *children = read(log)
    files, block = paths("binary", role, seed)
    (factual,) = read(files[0])
    if (
        original(g) != factual
        or digest(block) != m["block"]
        or digest(files[0]) != m["factual"]
    ):
        raise ValueError("different parent")
    for p in files[1:]:
        with (OUT / p.name).open("rb") as f:
            if f.read(p.stat().st_size) != p.read_bytes():
                raise ValueError("different parent tensors")
    n = m["n"]
    if len(children) != (EXTRA + HOLD) * n:
        raise ValueError("missed option")
    rng = seed ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    flows = itertools.islice(stream(rng ^ 0x41ED7AC5), TRIALS, None)
    rows = iter(decode(log.with_suffix(".bin")))
    audit_trajectory(factual, rows, rng)
    end = factual["end"]
    rule = Loom(role)
    outcomes = []
    for rep in range(EXTRA + HOLD):
        state = next(flows)
        group = []
        for a in range(n):
            b = children[rep * n + a]
            if (
                b["fork"] != [m["idx"], m["act"], rep + TRIALS, a, n]
                or b["start"] != end
            ):
                raise ValueError("wrong branch or stream")
            audit_trajectory(b, rows, state)
            end = b["end"]
            group.append(targets(b, rule))
        outcomes.append(group)
    if (
        next(rows, None) is not None
        or log.with_suffix(".bin.h").stat().st_size != end * 1028
    ):
        raise ValueError("incomplete observations")
    return outcomes


def identity():
    return {
        "source": digest(FIT),
        "observer": digest(PROGRAM),
        "policy": list(map(digest, actors("binary"))),
    }


def run_audit(timeout):
    data = load()
    plan = schedule(data)
    wait_for(OUT / "config.json", timeout)
    if (
        json.loads((OUT / "config.json").read_text())
        != ["sweep", digest(PROGRAM), *map(digest, actors("binary")), list(OPENINGS)]
        or json.loads((OUT / "roots.json").read_text()) != plan
    ):
        raise ValueError("wrong sampler or parent")
    train, test = {}, {}
    for m in data:
        key = m["key"]
        if key not in plan:
            continue
        wait_for(OUT / (key + ".gz"), timeout)
        board = audit(m)
        train[key] = board[:EXTRA]
        test[key] = board[EXTRA:]
        print("verified", len(train), len(board) * m["n"], flush=True)
    write(CHECK, dict(identity(), data=test))
    write(NEW, dict(identity(), data=train))


def more(data, *, held=False):
    meta = json.loads((CHECK if held else NEW).read_text())
    results = meta.pop("data")
    if meta != identity() or results.keys() != schedule(data).keys():
        raise ValueError("different roots")
    for m in data:
        if m["key"] in results:
            x = np.asarray(results[m["key"]], float)
            if (
                x.shape != (HOLD if held else EXTRA, m["n"], 4)
                or not np.isfinite(x).all()
                or not np.isin(x[:, :, [0, 3]], [0, 1]).all()
                or np.any(x < 0)
                or np.any(x > x[:, :, :1])
            ):
                raise ValueError("invalid continuation")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["collect", "audit"])
    cli.add_argument("--jobs", type=int, default=4)
    cli.add_argument("--timeout", type=int, default=0)
    args = cli.parse_args()
    if args.mode == "collect":
        build()
        b, c, d = actors("binary")
        plan = schedule(load())
        collect(
            OUT,
            [b, c],
            OPENINGS,
            "sweep",
            args.jobs,
            roots=plan,
            actor=PROGRAM,
            sparse=True,
            draft=d,
        )
    else:
        run_audit(args.timeout)
