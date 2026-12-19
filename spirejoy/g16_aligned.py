"""Collect fresh natural actions for the matched and reverse-jump diagnostics only."""

import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from g15_collect import HEAD
from g16_collect import (
    BUILD,
    OLD,
    ORIGINAL,
    OUT,
    ROLES,
    START,
    TRAIN,
    digest,
    replace,
    weights,
    write,
)

FOLDER = OUT / "aligned"
CODE = Path("knowledge/aligned16.rs")
SRC = BUILD / "examples/aligned16.rs"
BIN = BUILD / "target/release/examples/aligned16"
WEIGHT = 3.5


def build():
    SRC.write_text(
        replace(
            ORIGINAL.read_text(),
            [
                (
                    "    pub struct Prior {",
                    CODE.read_text() + "\n    pub struct Prior {",
                ),
                (
                    "let delta: Vec<_> = z.iter()",
                    f"prior_start(z,&x,&valid,{WEIGHT}); let delta: Vec<_> = z.iter()",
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
            "aligned16",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def plan():
    return {
        "sampler": digest(BIN),
        "source": digest(SRC),
        "code": digest(CODE),
        "parent": digest(OLD / "sampling.json"),
        "arms": list(map(digest, weights(START))),
        "weight": WEIGHT,
        "seeds": TRAIN,
        "script": digest(Path(__file__)),
    }


def collect(job):
    role, s = job
    f = FOLDER / f"{role}-{s}.gz"
    dst = f.with_suffix(".bin")
    tmp = f.with_suffix(".pending")
    if not f.exists():
        a, c, d = weights(START)
        r = subprocess.check_output(
            [BIN, a, c, role, str(s), "trace-cal", tmp, "--draft", d],
            env=dict(
                os.environ,
                SPIRE_RELATION=str(HEAD),
                SPIRE_ROOTS="[]",
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
        game = json.loads(r)
        if game.get("cap"):
            raise ValueError("unexpected simulator truncation")
        tmp.replace(dst)
        tmp.write_bytes(gzip.compress(r, compresslevel=2, mtime=0))
        tmp.replace(f)
        print(role, s, game["won"], flush=True)
    return [digest(f), digest(dst)]


if __name__ == "__main__":
    build()
    FOLDER.mkdir(exist_ok=True)
    write(FOLDER / "plan.json", plan())
    jobs = [(h, s) for s in TRAIN for h in ROLES]
    with ThreadPoolExecutor(3) as pool:
        write(
            FOLDER / "records.json",
            dict(
                zip([f"{h}-{s}" for h, s in jobs], pool.map(collect, jobs), strict=True)
            ),
        )
