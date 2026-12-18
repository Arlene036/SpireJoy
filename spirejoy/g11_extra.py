"""Repeat one ambiguous or large-margin decision per training run, without inspecting its outcomes."""

import gzip
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g7_build import WORK, replace
from g8_data import score
from g9_collect import (
    BASE,
    DATA,
    HIGH,
    ROLES,
    ROOT,
    SIM,
    TRAIN,
    digest,
    lock,
    planned,
    read,
    split,
    verify,
    weights,
    write,
)
from g9_collect import OUT as OLD
from g11_run import OUT
from joyrm.joy16 import Joy16RewardModel

EXTRA = OUT / "extra"
ENGINE = SIM.with_name("streams11")


def compile_sim():
    # The older replicated menus consumed at most three independent policy streams.
    # Skip the first 64 streams and share two new ones among every alternative.
    src = replace(
        (WORK / "examples/cover9.rs").read_text(),
        [
            (
                "let repetitions = match mode {",
                'if mode == "cal" {for _ in 0..64 {next(&mut streams);}}\nlet repetitions = match mode {\n"cal" => 65..67,',
            ),
        ],
    )
    f = WORK / "examples/streams11.rs"
    f.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", f], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            "streams11",
            "-j",
            "2",
        ],
        check=True,
        cwd=WORK,
    )


def select(g, indices):
    # Use directed graph coverage & original policy margin, never card names or returns.
    candidates = []
    for i, _, _, _, xs, z in g["kg"]:
        if i not in indices:
            continue
        lead, runner = np.sort(z)[-2:][::-1]
        forward, reverse = np.array(xs)[:, [0, 4]].T > 0
        cross = bool((forward & ~reverse).any() and (reverse & ~forward).any())
        candidates.append(
            (
                lead - runner >= 3,
                cross,
                int((forward ^ reverse).sum()),
                float(lead - runner),
                -i,
            )
        )
    if len(candidates) != len(set(indices)) or not candidates:
        raise ValueError("missing proposal")
    return -max(candidates)[-1]


def schedule():
    plan = planned()
    if lock(plan) != json.loads((OLD / "lock.json").read_text()):
        raise ValueError("training collection changed")
    out = {}
    for k, indices in plan.items():
        g, b, *_ = read(BASE / (k + ".gz"))
        out[k] = select(g, [b["fork"][0], *indices])
    return out


def checked(g, idx, rows):
    j = next(j for j, p in enumerate(g["picks"]) if p[-1] == idx)
    act, _, offers, _, _ = g["picks"][j]
    n = len(offers)
    if n < 2 or [b["fork"] for b in rows] != [
        [idx, act, r, a, n] for r in (65, 66) for a in range(n)
    ]:
        raise ValueError("incomplete replay")
    if any(b.get("cap") for b in rows):
        raise ValueError("capped continuation")


def collect(job):
    k, idx = job
    h, s = k.split("-")
    f = EXTRA / (k + ".gz")
    g = read(BASE / f.name)[0]
    if f.exists():
        checked(g, idx, read(f))
        return
    a, b, d = weights(HIGH)
    tmp = f.with_suffix(".pending")
    raw = subprocess.check_output(
        [ENGINE, a, b, h, s, "trace-cal", tmp, "--draft", d],
        env=dict(
            os.environ,
            SPIRE_RELATION=str(ROOT / HIGH / "relation.json"),
            SPIRE_ROOTS=json.dumps([idx]),
        ),
    )
    first, rest = raw.split(b"\n", 1)
    if json.loads(first) != g or digest(tmp) != digest(
        (BASE / f.name).with_suffix(".bin")
    ):
        raise ValueError("natural trajectory mismatch")
    rows = list(map(json.loads, rest.splitlines()))
    checked(g, idx, rows)
    tmp.write_bytes(gzip.compress(rest, compresslevel=2, mtime=0))
    tmp.replace(f)
    print(k, idx, len(rows), flush=True)


def signature(plan):
    return {
        "menus": plan,
        "prior": digest(OLD / "lock.json"),
        "sim": digest(ENGINE),
        "stream_positions": [65, 66],
        "source": digest(Path("g11_extra.py")),
    }


def merged(data):
    plan = schedule()
    if signature(plan) != json.loads((EXTRA / "protocol.json").read_text()):
        raise ValueError("replay protocol")
    jobs = planned()
    judge = Joy16RewardModel()
    parts, pay, old, meta = data
    new = dict(old)
    hashes = {}
    for s in TRAIN:
        for h, hero in enumerate(ROLES):
            k = f"{hero}-{s}"
            f = EXTRA / (k + ".gz")
            i = plan[k]
            idx = ((h, s), i)
            g, *base = read(BASE / f.name)
            verify(g, base)
            group = (
                base
                if base[0]["fork"][0] == i
                else split(g, read(DATA / f.name), jobs[k])[i]
            )
            np.testing.assert_allclose(
                np.array([score(b, judge) for b in group]).reshape(2, -1, 2).mean(0),
                old[idx],
            )
            rows = read(f)
            checked(g, i, rows)
            added = np.asarray([score(b, judge) for b in rows]).reshape(2, -1, 2)
            new[idx] = 0.5 * old[idx] + 0.5 * added.mean(0)
            hashes[k] = digest(f)
    return (
        parts,
        pay,
        new,
        dict(meta, extra=hashes, protocol=digest(EXTRA / "protocol.json")),
    )


def main(jobs):
    EXTRA.mkdir(parents=True, exist_ok=True)
    plan = schedule()
    compile_sim()
    write(EXTRA / "protocol.json", signature(plan))
    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(collect, plan.items()))
    write(EXTRA / "protocol.json", signature(plan))


if __name__ == "__main__":
    main(int(sys.argv[1]))
