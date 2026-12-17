"""Enumerate *all* natural reward menus without consulting offer identities.

A separate collector for future data, never a dependency of the fitted Stride
agent. Each shard contains one opening for both characters from FIT only.
"""

import argparse
import json
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from horizon_collect import WORK
from stride_collect import ROOT, actors
from stride_data import FIT
from stride_events import windows
from v9_collect import ROLES, collect, digest, read

SOURCE = WORK / "examples/stride.rs"
PIN = "4baed972d70430f3ddafff538a703f29816a391314e21663dd43abaac8fe9a3c"
BINARY = WORK / "target/release/examples/stride_full"


def build():
    if digest(SOURCE) != PIN:
        raise ValueError("build the pinned short observer first")
    src = SOURCE.read_text()
    for before, after in [
        ("BTreeMap<u8, Root>", "BTreeMap<(u8, usize), Root>"),
        (
            "path.first.is_none() && take",
            'path.first.is_none() && (mode == "train" || take)',
        ),
        (
            "roots.insert(\n                                d.act,",
            "roots.insert(\n                                (d.act, writer.count),",
        ),
        ("for (act, r) in roots", "for ((act, _), r) in roots"),
    ]:
        if src.count(before) != 1:
            raise ValueError("unexpected short observer code")
        src = src.replace(before, after)
    dest = WORK / "examples/stride_full.rs"
    dest.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", dest], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "stride_full",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def verify(main, children):
    expected = {i: (act, len(opts)) for act, _, opts, _, i in main["picks"]}
    if len(expected) != len(main["picks"]):
        raise ValueError("duplicate reward menu")
    observed = {}
    for g in children:
        i, a, _, _, n = g["fork"]
        if (
            set(g) != {"fork", "end", "suffix"}
            or len(g["suffix"]) > 3
            or expected.get(i) != (a, n)
        ):
            raise ValueError("incorrect menu or future fields")
        observed[i] = (a, n)
    if observed != expected:
        raise ValueError("unexplored menu")
    hist = Counter()
    for _, board in windows(children, 2):
        hist["horizon_" + str(0 if board is None else board.shape[2])] += 1
    return dict(
        hist,
        menus=len(expected),
        options=sum(n for a, n in expected.values()),
        forks=len(children),
    )


def expand(index, jobs):
    if not 0 <= index < len(FIT):
        raise ValueError("training starts only")
    s = FIT[index]
    folder = ROOT / "full" / str(index)
    b, c, d = actors()
    collect(folder, [b, c], [s], "train", jobs, actor=BINARY, draft=d)
    summary = {}
    for role in ROLES:
        name = f"{role}-{s}"
        p = folder / name
        q = ROOT / "train" / name
        main, *children = read(p.with_suffix(".gz"))
        natural, *old = read(q.with_suffix(".gz"))
        if main != natural or any(
            digest(p.with_suffix(e)) != digest(q.with_suffix(e))
            for e in (".bin", ".bin.h")
        ):
            raise ValueError("changed natural rollout or learner inputs")
        summary[role] = dict(
            verify(main, children), previous=len({g["fork"][0] for g in old})
        )
    print(index, summary, flush=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument(
        "--jobs", type=int, default=2, choices=[1, 2], help="roles per shard"
    )
    p.add_argument("--parallel", type=int, default=1, help="shards in flight")
    p.add_argument("shards", nargs="+", type=int, choices=range(len(FIT)))
    cfg = p.parse_args()
    if cfg.build:
        build()
    if len(set(cfg.shards)) != len(cfg.shards) or cfg.parallel < 1:
        p.error("use distinct shards and positive concurrency")
    with ThreadPoolExecutor(cfg.parallel) as pool:
        work = [pool.submit(expand, shard, cfg.jobs) for shard in cfg.shards]
        for job in work:
            job.result()
