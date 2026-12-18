"""Factorial build × combat continuations, with a separate sampling intervention."""

import argparse
import json
import subprocess
from pathlib import Path

import joy16_continue as prev
from joy15_probe import replace
from joy16_eval import actors
from v9_collect import collect, digest

ROOT = Path("runs/joy17")
# Arrangement: build (including rewards), combat, sampling.
ARMS = {
    "ww": ("binary", "binary", "standard"),
    "jw": ("joy16", "binary", "standard"),
    "wj": ("binary", "joy16", "standard"),
    "jj": ("joy16", "joy16", "standard"),
    "trial": ("joy16", "joy16", "trial"),
}
# Separate follow-up after the combined-temperature pilot. Each intervention
# changes only one route from the matched Joy16 continuation schedule.
INTERVENTION = {
    "draft": "if d.dtype == dt::CARD_REWARD { 1.5f32 }",
    "build": "if d.dtype == dt::CARD_REWARD || (path.first.is_some() && !row.is_combat) {",
    "combat": "if row.is_combat { 1.5f32 }",
}
EXTRA = {k: ("joy16", "joy16", k) for k in INTERVENTION}
STREAMS = range(12, 15)


def weights(arm):
    a, b, _ = (ARMS | EXTRA)[arm]
    return (actors(a)[0], actors(b)[1], actors(a)[2])


def exe(schedule):
    return prev.BUILD / "target/release/examples" / ("factor_" + schedule)


def compile_probe(split=False):
    if (
        digest(prev.EXE)
        != json.loads((prev.ROOT / "suffix.json").read_text())["program"]
    ):
        raise ValueError("changed precursor")
    source = (prev.BUILD / "examples/continuation.rs").read_text()
    for schedule in INTERVENTION if split else ("standard", "trial"):
        jobs = [("12..13", "12..15")]
        if schedule == "trial":
            jobs.append(
                (
                    "let rate = if d.dtype == dt::CARD_REWARD {",
                    """let rate = if path.first.is_some() {
                if d.dtype == dt::CARD_REWARD || row.is_combat {1.5f32} else {2.5f32}
            } else if d.dtype == dt::CARD_REWARD {""",
                )
            )
        if schedule == "build":
            # Draft already samples at 2.5. Only other build decisions change.
            jobs.append(
                (
                    "let rate = if d.dtype == dt::CARD_REWARD {",
                    "let rate = " + INTERVENTION[schedule],
                )
            )
        elif schedule in INTERVENTION:
            condition = INTERVENTION[schedule].removeprefix("if ")
            jobs.append(
                (
                    "let rate = if d.dtype == dt::CARD_REWARD {",
                    "let rate = if path.first.is_some() && "
                    + condition
                    + " else if d.dtype == dt::CARD_REWARD {",
                )
            )
        f = prev.BUILD / f"examples/factor_{schedule}.rs"
        f.write_text(replace(source, jobs))
        subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", f], check=True)
        subprocess.run(
            [
                "cargo",
                "+1.99.1",
                "build",
                "--release",
                "--offline",
                "--locked",
                "--example",
                f.stem,
                "-j",
                "2",
            ],
            cwd=prev.BUILD,
            check=True,
        )


def run(jobs, split=False):
    b, c, d = prev.prefix("binary")
    roots = prev.plan()
    for arm, (_, _, schedule) in (EXTRA if split else ARMS).items():
        out = ROOT / ("cross-" + arm)
        collect(
            out,
            [b, c],
            prev.OPENINGS,
            "sweep",
            jobs,
            roots=roots,
            actor=exe(schedule),
            sparse=True,
            draft=d,
            after=weights(arm),
        )
        for key, idx in roots.items():
            file = key + ".gz"
            main, *games = prev.read(out / file)
            ref = prev.read(prev.ROOT / "suffix-binary" / file)[0]
            if main != ref:
                raise ValueError("different opening or instrumented prefix")
            act = next(p[0] for p in main["picks"] if p[-1] == idx)
            if [g["fork"] for g in games] != [
                [idx, act, t, i, 4] for t in STREAMS for i in range(4)
            ]:
                raise ValueError("missing option or stream")
            if (
                arm in ("ww", "jj")
                and games[:4]
                != prev.read(prev.ROOT / ("suffix-" + ARMS[arm][0]) / file)[1:]
            ):
                raise ValueError("failed exact replay")
        print("checked", arm, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--jobs", type=int, default=6)
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--split", action="store_true")
    a = cli.parse_args()
    if a.build:
        compile_probe(a.split)
    run(a.jobs, a.split)
