"""Independent randomization of simulated search worlds for training only."""

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import g122_collect as old
from g39_build import WORK, one
from g53_screen import execute
from g122_entries import BASE, load
from g122_runner import BIN as DEFAULT
from g122_runner import patch as reference
from v8_collect import digest

BIN = DEFAULT.with_name("roll122salt")
ROOT = BASE / "varied"
manifest0 = old.manifest
settings0 = old.settings


def build():
    p = WORK / "examples/roll122salt.rs"
    s = reference(p.with_name("scratch39.rs").read_text())
    p.write_text(
        one(
            s,
            "SALT54.set(0);",
            'SALT54.set(std::env::var("SPIRE_SAMPLE122").map_or(0,|s|s.parse().unwrap()));',
        )
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll122salt",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def run(t, stream, key, dst, actor):
    from g117_encounters import run as do

    def sample(*args):
        c, e = settings0(*args)
        c[0] = BIN
        e["SPIRE_SAMPLE122"] = str(1000000007 * stream + t["opening"])
        return c, e

    return do(t, stream, key, dst, sample)


def manifest():
    return manifest0() | {
        "extra": digest(Path(__file__)),
        "runner": digest(BIN),
        "plan": digest(Path("GRAPH122_SALT.md")),
    }


def switch():
    return patch.multiple(old, ROOT=ROOT, manifest=manifest, run=run)


if __name__ == "__main__":
    build()
    for h in ("Ironclad", "Silent"):
        t = next(x for x in load("train") if x["hero"] == h)
        c, e = settings0("parent", h, t["opening"], False)
        x = execute(c, e)
        c[0] = BIN
        y = execute(c, e)
        if x.stdout != y.stdout or x.stderr != y.stderr:
            raise ValueError("zero salt differs")
    with switch():
        old.main(int(sys.argv[1]))
