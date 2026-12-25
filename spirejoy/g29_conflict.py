"""All-action replay at the first draft whose top choice changes with graph scoring."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from g26_eval import STREAM, encode
from g28_build import BUILD, TARGET
from g28_eval import contrast
from g29_eval import POLICIES, lock, read
from g29_measures import conflict, facts
from joyrm.scratch27 import evaluate
from v8_collect import digest

REPS = 4
COUNT = 48
METRICS = ("floor", "won", "acts", "cleared", "joy", "links3", "draws3", "productive")
BIN = BUILD / "target/release/examples/sweep29"


def build():
    source = TARGET.read_text()
    anchor = '"sweep" => 0..1,'
    if source.count(anchor) != 1:
        raise ValueError("wrong simulator")
    path = TARGET.with_name("sweep29.rs")
    path.write_text(source.replace(anchor, f'"sweep" => 0..{REPS},'))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "sweep29",
            "--locked",
            "--release",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def sample(job):
    root, case = job
    exp = case["conflict"]
    env = dict(
        os.environ,
        SPIRE_RELATION=str(root / "edges.json"),
        SPIRE_STREAM=str(STREAM),
        VECLIB_MAXIMUM_THREADS="1",
    )
    env.pop("SPIRE_COMBAT_PANEL", None)
    with TemporaryDirectory() as tmp:
        cmd = [
            BIN,
            root / "build.e2ew",
            root / "combat.e2ew",
            case["hero"],
            str(case["opening"]),
            "sweep",
            str(Path(tmp) / "rows"),
            str(exp["at"]),
        ]
        blob = subprocess.check_output(cmd, env=env, timeout=120)
    orig, *forks = map(json.loads, blob.splitlines())
    if (
        conflict(orig) != exp
        or orig["picks"] != case["picks"]
        or orig["floor"] != case["floor"]
        or evaluate(orig)["joy"] != case["joy"]
    ):
        raise ValueError("different natural trajectory")
    if [g["fork"] for g in forks] != [
        [exp["at"], exp["act"], i, a, exp["n"]]
        for i in range(REPS)
        for a in range(exp["n"])
    ]:
        raise ValueError("missing alternative")
    data = []
    for g in forks:
        info = {"floor": g["floor"], **evaluate(g), **facts(g)}
        data.append({k: info[k] for k in METRICS})

    def average(j):
        return {
            "opening": case["opening"],
            **{k: mean(x[k] for x in data[j :: exp["n"]]) for k in METRICS},
        }

    return len(forks), average(exp["plus"]), average(exp["raw"])


def report(key, workers=4):
    cells = {}
    for h, rows in read(key).items():
        cases = [r for r in rows if r["conflict"] is not None]
        chosen = [r for r in cases if r["opening"] < 119901000][: COUNT // 2]
        rest = [r for r in cases if r["opening"] >= 119901000][: COUNT // 2]
        n = min(len(chosen), len(rest))
        if n < 2:
            cells[h] = {"eligible": len(cases), "n": 0}
            continue
        with ThreadPoolExecutor(workers) as pool:
            results = list(
                pool.map(sample, [(POLICIES[key], r) for r in chosen[:n] + rest[:n]])
            )
        counts, plus, raw = zip(*results, strict=True)
        cells[h] = {
            "n": 2 * n,
            "eligible": len(cases),
            "branches": sum(counts),
            "delta": contrast(plus, raw, METRICS),
            "graph_first": {k: mean(r[k] for r in plus) for k in METRICS},
            "policy_first": {k: mean(r[k] for r in raw) for k in METRICS},
            "deeper": sum(
                x["floor"] > y["floor"] for x, y in zip(plus, raw, strict=True)
            ),
            "shallower": sum(
                x["floor"] < y["floor"] for x, y in zip(plus, raw, strict=True)
            ),
        }
        print(h, n * 2, cells[h]["delta"]["floor"], flush=True)
    Path(f"results/graph29-conflict-{key}.json").write_text(
        encode(
            {"cells": cells, "repeats": REPS, "runner": digest(BIN), "lock": lock(key)}
        )
        + "\n"
    )


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "build":
        build()
    else:
        report(sys.argv[1])
