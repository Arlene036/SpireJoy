"""Independent confirmation streams for same-state alternatives.

Hold the environment opening, parent, legal menu, behavior actor and all
temperatures fixed. Skip both policy streams already used for discovery.
These rollouts are not used to train or score the released Span agents.
"""

import argparse
import json
import subprocess
from collections import Counter
from itertools import islice

from horizon_collect import WORK
from loom_cache import SHARDS
from prism_cache import files, stream
from prism_collect import TRAIN, actors, verify
from prism_forks import audit_trajectory, schedule
from span_audit import remaining
from span_data import ROOT
from v9_collect import ROLES, collect, digest, read
from v9_data import decode

SOURCE = WORK / "examples/prism_forks.rs"
PIN = "07e9d294adcf2b5673bcdd3d3760c3af7e46471eebf1539c1e118af4039b3582"
BINARY = WORK / "target/release/examples/span_confirm"
OFFSET = 2


def build():
    if digest(SOURCE) != PIN:
        raise ValueError("need pinned fork observer")
    code = SOURCE.read_text()
    old = '"sweep" => 0..2,'
    if code.count(old) != 1:
        raise ValueError("unexpected stream selection")
    new = """"sweep" => {
            for _ in 0..2 {
                next(&mut streams);
            }
            2..4
        },"""
    src = WORK / "examples/span_confirm.rs"
    src.write_text(code.replace(old, new))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", src], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "span_confirm",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def seeds(role, opening):
    if role not in ROLES:
        raise ValueError("unknown character")
    parent = opening ^ (0x9ABA60F if role == "Silent" else 0x1EDC344)
    draws = list(islice(stream(parent ^ 0x41ED7AC5), OFFSET + 2))
    if len(set(draws)) != len(draws):
        raise ValueError("duplicate stream")
    return parent, draws[OFFSET:]


def audit(role, s, i, folder):
    dest = folder / f"{role}-{s}"
    source, inputs, hidden = files(role, s)[1]
    (original,) = read(source)
    parent, *children = read(dest.with_suffix(".gz"))
    if parent != original:
        raise ValueError("changed parent")
    for p in (inputs, hidden):
        with (folder / p.name).open("rb") as f:
            if f.read(p.stat().st_size) != p.read_bytes():
                raise ValueError("changed parent features")
    ((act, _, opts, _, _),) = [u for u in parent["picks"] if u[-1] == i]
    n = len(opts)
    start, streams = seeds(role, s)
    if len(children) != 2 * n:
        raise ValueError("incomplete coverage")
    rows = iter(decode(dest.with_suffix(".bin")))
    audit_trajectory(parent, rows, start)
    cursor = parent["end"]
    hist = Counter(menus=1, options=n, terminals=len(children))
    for rep, seed in enumerate(streams):
        for j in range(n):
            g = children[rep * n + j]
            if g["fork"] != [i, act, rep + OFFSET, j, n] or g["start"] != cursor:
                raise ValueError("mismatched branch")
            audit_trajectory(g, rows, seed)
            hist.update(won=int(g["won"]), suffix_decisions=g["end"] - cursor)
            cursor = g["end"]
    if (
        next(rows, None) is not None
        or (folder / hidden.name).stat().st_size != cursor * 1028
    ):
        raise ValueError("unexpected trailing data")
    return hist


def gather(a, b, jobs, *, after=None):
    indices = range(a, b)
    targets = schedule(indices)
    cohort = "confirm" if after is None else "refork"
    folder = ROOT / cohort / f"{a}-{b - 1}"
    build_actor, combat, draft = actors()
    tasks = collect(
        folder,
        [build_actor, combat],
        [TRAIN[j] for j in indices],
        "sweep",
        jobs,
        roots=targets,
        actor=BINARY,
        draft=draft,
        sparse=True,
        after=after,
    )
    hist = {k: Counter() for k in ROLES}
    for role, s, p in tasks:
        hist[role].update(audit(role, s, targets[p.stem], folder))
    result = {"program": digest(BINARY), "streams": [2, 3], "stats": hist}
    if after is not None:
        result["continuation_actors"] = list(map(digest, after))
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(folder, hist, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=3)
    cli.add_argument("--build", action="store_true")
    cli.add_argument(
        "--first", action="store_true", help="collect only the first shard"
    )
    args = cli.parse_args()
    verify()
    if args.build:
        build()
    for a, b in (*SHARDS, *remaining()):
        gather(a, b, args.jobs)
        if args.first:
            break
