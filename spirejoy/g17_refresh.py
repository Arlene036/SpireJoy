"""Paired diagnostic. Change only the combat executor after an identical draft intervention."""

import gzip
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g6_run import graph
from g15_data import payment
from g15_model import signal
from g17_collect import (
    BUILD,
    DATA,
    FOLDER,
    HEAD,
    OUT,
    REPS,
    ROLES,
    SOURCE,
    START,
    TRAIN,
    choose,
    digest,
    read,
    replace,
    verify,
    weights,
    write,
)
from g17_data import LABELS, split_rows, validate
from g17_fit import RECEIPT, model, validated
from g17_reliability import conflict
from joyrm.joy17 import Joy17RewardModel
from prism_cache import stream
from v9_data import decode

# Supplementary experiment. Evenly spaced training openings, no payoff or card filter.
OPENINGS = TRAIN[::4]
ARMS = ("guide", "first")
DEST = OUT / "refresh"
SRC = BUILD / "examples/refresh17.rs"
BIN = BUILD / "target/release/examples/refresh17"


def build():
    SRC.write_text(
        replace(
            SOURCE.read_text(),
            [
                (
                    'assert!(matches!(mode, "train" | "confirm" | "sweep"));',
                    'assert!(matches!(mode, "train" | "confirm" | "sweep" | "cal"));',
                ),
                (
                    "let mut end = after.as_ref().unwrap_or(&actor).simulate(",
                    "let executor = if rep == 0 { &actor } else { after.as_ref().unwrap_or(&actor) };\nlet mut end = executor.simulate(",
                ),
            ],
        )
    )
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", SRC], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "refresh17",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def plan():
    for k in ARMS:
        validated(k)
    return {
        "openings": OPENINGS,
        "source": digest(SRC),
        "code": digest(Path(__file__)),
        "bin": digest(BIN),
        "training": digest(RECEIPT),
        "head": digest(HEAD),
        "prefix": list(map(digest, weights(START))),
        "combat": {k: digest(weights(model(k))[1]) for k in ARMS},
    }


def run(job):
    h, s, k = job
    tag = f"{h}-{s}"
    dest = DEST / f"{tag}-{k}.gz"
    g, *parent = read(DATA / f"{tag}.gz")
    if dest.exists():
        return digest(dest)
    a, c, d = weights(START)
    after = c if k == "identity" else weights(model(k))[1]
    roots = choose(g, h, s)
    with TemporaryDirectory(dir=DEST) as td:
        tmp = Path(td) / "rows"
        raw = subprocess.check_output(
            [
                BIN,
                a,
                c,
                h,
                str(s),
                "trace-cal",
                tmp,
                "--draft",
                d,
                "--after",
                a,
                after,
                d,
            ],
            env=dict(
                os.environ,
                SPIRE_ROOTS=json.dumps(roots),
                SPIRE_RELATION=str(HEAD),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
        main, *lines = map(json.loads, raw.splitlines())
        if main != g or digest(tmp) != digest(FOLDER / (tag + ".bin")):
            raise ValueError("prefix changed")
        verify(main, lines, roots)
        tail = Path(str(tmp) + ".tail")
        if k == "identity" and (
            parent != lines or digest(tail) != digest(DATA / (tag + ".bin"))
        ):
            raise ValueError("control replay failed")
        rng = stream(s ^ (0x9ABA60F if h == "Silent" else 0x1EDC344) ^ 0x41ED7AC5)
        streams = {(i, r): next(rng) for i in roots for r in REPS}
        for b, rows in split_rows(lines, decode(tail)):
            i, _, r, _, _ = b["fork"]
            validate(b, rows, streams[i, r])
        tmp.write_bytes(gzip.compress(raw, compresslevel=2, mtime=0))
        tmp.replace(dest)
    print(h, s, k, flush=True)
    return digest(dest)


def contrast(old, new, delta):
    if old.shape != new.shape or len(old) != 2:
        raise ValueError("incomplete pairing")
    d = new - old
    base, trial = old.mean(0), new.mean(0)
    x, y = base[:, 2], trial[:, 2]
    i, j = np.triu_indices(len(x), 1)
    u, v = x[i] - x[j], y[i] - y[j]
    test = (np.abs(u) > 1e-8) & (np.abs(v) > 1e-8)
    return Counter(
        menus=1,
        streams=d.shape[0] * d.shape[1],
        changed=int((np.abs(d[:, :, 2]) > 1e-8).sum()),
        gained=int((d[:, :, 0] > 0).sum()),
        lost=int((d[:, :, 0] < 0).sum()),
        pairs=len(i),
        strict=int(test.sum()),
        flips=int(((u * v < 0) & test).sum()),
        disjoint_winners=int(not np.any((x >= x.max() - 1e-8) & (y >= y.max() - 1e-8))),
        conflicts=int(delta is not None),
        margin=0 if delta is None else float((y - x) @ delta),
        reward=float(d[:, :, 2].sum()),
    )


def report():
    judge = Joy17RewardModel()
    targets = graph()["targets"]
    sums = {
        k: {h: Counter() for h in ROLES}
        for k in ("guide-parent", "first-parent", "first-guide")
    }
    for h in ROLES:
        for s in OPENINGS:
            tag = f"{h}-{s}"
            g, *_ = read(DATA / (tag + ".gz"))
            roots = json.loads((LABELS / (tag + ".json")).read_text())["roots"]
            games = {k: read(DEST / f"{tag}-{k}.gz")[1:] for k in ARMS}
            for p, (i, _, _, z, x, _) in zip(g["picks"], g["kg"], strict=True):
                if str(i) not in roots:
                    continue
                ref = np.array(roots[str(i)])
                mapped = np.array(
                    [kind == 17 and str(v) in targets for kind, v in p[2]]
                )
                diff = conflict(z, signal(np.array(x)), mapped)
                data = {"parent": ref}
                for k, records in games.items():
                    score = [
                        payment(row, judge)
                        for row in records
                        if row["fork"][0] == i and row["fork"][2] in REPS
                    ]
                    data[k] = np.array(score).reshape(ref.shape)
                for pair, roles in sums.items():
                    k, j = pair.split("-")
                    roles[h].update(contrast(data[j], data[k], diff))
    write(
        Path("results/graph17-refresh.json"),
        {"summary": sums, "plan": plan(), "records": digest(DEST / "records.json")},
    )
    print(sums)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        DEST.mkdir(exist_ok=True)
        write(DEST / "plan.json", plan())
        jobs = [(h, OPENINGS[0], "identity") for h in ROLES]
        with ThreadPoolExecutor(int(sys.argv[1])) as pool:
            ids = list(pool.map(run, jobs))
            tasks = [(h, s, k) for s in OPENINGS for h in ROLES for k in ARMS]
            log = list(pool.map(run, tasks))
        write(DEST / "records.json", {"identity": ids, "pairs": log})
        report()
