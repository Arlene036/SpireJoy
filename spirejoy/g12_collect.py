"""Allocate extra all-action suffixes using disagreement in paired binary outcomes."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g7_build import WORK, replace
from g9_collect import (
    BASE,
    DATA,
    HIGH,
    ROOT,
    SIM,
    digest,
    planned,
    read,
    split,
    verify,
    weights,
    write,
)
from g11_extra import EXTRA, schedule, signature

OUT = Path("runs/g12")
MORE = OUT / "extra"
CHECK = OUT / "validation"
ENGINE = SIM.with_name("streams12")
TRAIN_REPS = (67, 68)
VALID_REPS = (69, 70)


def compile_sim():
    src = replace(
        (WORK / "examples/cover9.rs").read_text(),
        [
            (
                "let repetitions = match mode {",
                'if mode=="cal" {for _ in 0..66 {next(&mut streams);}}\nlet repetitions = match mode {\n"cal" => 67..71,',
            )
        ],
    )
    f = WORK / "examples/streams12.rs"
    f.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", f], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "streams12",
            "-j",
            "2",
        ],
        check=True,
        cwd=WORK,
    )


def priority(wins, z, i):
    # Pairwise differences remove fluctuations shared by every choice.
    y = np.asarray(wins, dtype=float)
    if y.shape != (2, len(z)) or len(z) < 2:
        raise ValueError("partial menu")
    d = y[0] - y[1]
    gap = sorted(z, reverse=True)
    return (float(np.var(d)), float(gap[0] - gap[1]), -i)


def plan():
    covered = schedule()
    if signature(covered) != json.loads((EXTRA / "protocol.json").read_text()):
        raise ValueError("earlier panel changed")
    result = {}
    for k, indices in planned().items():
        f = BASE / (k + ".gz")
        g, *b = read(f)
        verify(g, b)
        groups = split(g, read(DATA / f.name), indices)
        groups[b[0]["fork"][0]] = b
        del groups[covered[k]]
        logits = {r[0]: r[-1] for r in g["kg"]}
        if len(groups) != 3:
            raise ValueError("expected three unused menus per trajectory")

        def key(i, groups=groups, logits=logits):
            wins = np.asarray([q["won"] for q in groups[i]]).reshape(2, -1)
            return priority(wins, logits[i], i)

        idx = max(groups, key=key)
        variance, margin, _ = key(idx)
        result[k] = {
            "idx": idx,
            "variance": variance,
            "margin": margin,
            "options": len(logits[idx]),
        }
    return result


def protocol(jobs):
    return {
        "menus": jobs,
        "actors": list(map(digest, weights(HIGH))),
        "parent": digest(EXTRA / "protocol.json"),
        "sim": digest(ENGINE),
        "source": digest(Path("g12_collect.py")),
        "train": list(TRAIN_REPS),
        "audit": list(VALID_REPS),
    }


def check(g, idx, rows, reps):
    act, _, opts, _, _ = next(p for p in g["picks"] if p[-1] == idx)
    n = len(opts)
    if n < 2 or [r["fork"] for r in rows] != [
        [idx, act, v, a, n] for v in reps for a in range(n)
    ]:
        raise ValueError("invalid fork coverage")
    if any(r.get("cap") for r in rows):
        raise ValueError("incomplete continuation")


def collect(job):
    k, r = job
    idx = r["idx"]
    h, s = k.split("-")
    f = BASE / (k + ".gz")
    g = read(f)[0]
    locations = ((MORE, TRAIN_REPS), (CHECK, VALID_REPS))
    if all((d / f.name).is_file() for d, _ in locations):
        for d, reps in locations:
            check(g, idx, read(d / f.name), reps)
        return
    a, b, c = weights(HIGH)
    tmp = MORE / (k + ".check")
    raw = subprocess.check_output(
        [ENGINE, a, b, h, s, "trace-cal", tmp, "--draft", c],
        env=dict(
            os.environ,
            SPIRE_RELATION=str(ROOT / HIGH / "relation.json"),
            SPIRE_ROOTS=json.dumps([idx]),
        ),
    )
    first, rest = raw.split(b"\n", 1)
    if json.loads(first) != g or digest(tmp) != digest(f.with_suffix(".bin")):
        raise ValueError("natural rollout mismatch")
    tmp.unlink()
    lines = rest.splitlines(keepends=True)
    n = r["options"] * 2
    for (d, reps), batch in zip(locations, (lines[:n], lines[n:]), strict=True):
        check(g, idx, list(map(json.loads, batch)), reps)
        dst = d / f.name
        data = gzip.compress(b"".join(batch), compresslevel=2, mtime=0)
        if dst.exists() and dst.read_bytes() != data:
            raise ValueError("non-deterministic replay")
        t = dst.with_suffix(".tmp")
        t.write_bytes(data)
        t.replace(dst)
    print(k, idx, r["variance"], n, flush=True)


def main(workers):
    for d in (MORE, CHECK):
        d.mkdir(parents=True, exist_ok=True)
    compile_sim()
    menu = plan()
    write(OUT / "sampling.json", protocol(menu))
    print(
        "planned",
        len(menu),
        sum(r["options"] for r in menu.values()),
        sum(r["variance"] > 0 for r in menu.values()),
        flush=True,
    )
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(collect, menu.items()))
    write(OUT / "sampling.json", protocol(menu))


if __name__ == "__main__":
    main(int(sys.argv[1]))
