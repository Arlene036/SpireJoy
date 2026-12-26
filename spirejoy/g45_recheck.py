"""Replicate the apparent outside-option advantage with fresh policy randomness."""

import json
import os
import subprocess
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from g26_eval import HEROES, encode
from g33_fixed import interval
from g34_build import BUILD, TARGET
from g39_build import one
from g44_data import PRE, jobs, path
from g44_train import load, values
from g45_data import OUT
from joyrm.settled30 import evaluate
from v8_collect import digest

BIN = BUILD / "target/release/examples/confirm45"


def build():
    src = TARGET.with_name("scratch44.rs").read_text()
    dest = TARGET.with_name("confirm45.rs")
    dest.write_text(
        one(
            src,
            '"sweep" => 0..5,',
            '"sweep" => {for _ in 0..3 {next(&mut streams);} 4..13},',
        )
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "confirm45",
            "--release",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def effects(g):
    e = evaluate(g, full=True)
    return [e["won"], e["joy"], e["cleared"], e["acts"]]


def confirm(r):
    tag, h, s = jobs("panel")[r["case"]]
    env = dict(
        {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")},
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_STREAM="733",
        SPIRE_RELATION=str(PRE / "edges.json"),
        SPIRE_COMBAT_PANEL="1",
    )
    with TemporaryDirectory(dir=OUT) as temp:
        f = Path(temp) / "rows"
        data = subprocess.check_output(
            [BIN, PRE / "build.e2ew", PRE / "combat.e2ew", h, str(s), "sweep", f],
            env=env,
            timeout=180,
        )
        if f.read_bytes() != zlib.decompress(
            path((tag, h, s)).with_suffix(".z").read_bytes()
        ):
            raise ValueError("factual state changed")
    _g, *branches = map(json.loads, data.splitlines())
    n = r["n_classes"]
    if [v["fork"] for v in branches] != [
        [r["index"], branches[0]["fork"][1], m, a, n]
        for m in range(4, 13)
        for a in range(n)
    ]:
        raise ValueError("different action set")
    if [effects(g) for g in branches[:n]] != r["returns"][-1]:
        raise ValueError("stream four failed to replay")
    if any("cap" in row for row in branches[n:]):
        raise ValueError("censored confirmation")
    mask = r["cls_kind"] == 18
    q = np.concatenate(
        [
            values(
                {
                    **r,
                    "returns": [
                        [effects(v) for v in branches[j : j + n]]
                        for j in range(start, start + 4 * n, n)
                    ],
                }
            )
            for start in (n, 5 * n)
        ]
    )
    diff = q[:, mask] - q[:, ~mask]
    return [
        int((diff > 1e-9).all()),
        int((diff.mean(0) > 1e-9).all()),
        float(diff.mean()),
        int((diff > 0).all(1).sum()),
    ]


def main():
    build()
    by, info = load("panel")
    report = {"sample": info, "binary": digest(BIN)}
    with ThreadPoolExecutor(3) as pool:
        for h in HEROES:
            subset = []
            for r in by[10]:
                if r["hero"] != h:
                    continue
                q = values(r)
                skip = r["cls_kind"] == 18
                if skip.any() and ((q[:, skip] - q[:, ~skip]) > 1e-9).all():
                    subset.append(r)
            hits, avg, diff, each = zip(*pool.map(confirm, subset), strict=True)
            report[h] = {
                "n": len(hits),
                "all_eight": sum(hits),
                "best_mean": sum(avg),
                "positive_streams": sum(each),
                "vs_uniform_non_skip": interval(diff),
            }
            print(h, report[h], flush=True)
    Path("results/graph45-confirm.json").write_text(encode(report) + "\n")


if __name__ == "__main__":
    main()
