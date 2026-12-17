"""Instrument a private copy of the frozen v9 collector. Require exact trajectory parity."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from switch_collect import ROOT as ARCHIVE
from switch_collect import TRAIN, audit_prefix, files
from v9_collect import ROLES, collect, digest, read

ROOT = Path("runs/horizon")
WORK = ROOT / "build"
BINARY = WORK / "target/release/examples/horizon"
SOURCE = Path("examples/v9.rs")
PIN = "94109abe06eaac29ea119966c94e9aae8b630c614a8e88b6333029b1fb5916b4"


def build():
    # The original binary's byte hash is part of every archived split manifest.
    if digest(SOURCE) != PIN:
        raise ValueError("re-audit the observer against the new simulator")
    (WORK / "examples").mkdir(parents=True, exist_ok=True)
    (WORK / "Cargo.toml").write_text(
        Path("Cargo.toml").read_text().replace("../sts2-rs/", "../../../../sts2-rs/")
    )
    shutil.copyfile("Cargo.lock", WORK / "Cargo.lock")
    source = SOURCE.read_text()
    for old, new in [
        (
            "current: Option<usize>,",
            "current: Option<usize>,\n    final_ids: Vec<usize>,",
        ),
        (
            'if d.act == 3 && v.room == "boss" {',
            """if d.act == 3 && v.room == "boss" && previous != Some(v.fight) {
                    self.final_ids.push(v.fight);
                }
                {""",
        ),
        (
            "let mut step = path.history.advance",
            """let prefix = path.history.fights.len();
        let mut step = path.history.advance""",
        ),
        (
            '"bosses":path.history.fights,',
            """"bosses":path.history.final_ids.iter()
                .map(|&i| (i, &path.history.fights[&i])).collect::<BTreeMap<_,_>>(),
                "suffix":path.history.fights.values().skip(prefix).collect::<Vec<_>>(),""",
        ),
    ]:
        if source.count(old) != 1:
            raise ValueError("unexpected observer structure")
        source = source.replace(old, new)
    (WORK / "examples/horizon.rs").write_text(source)
    for args in (
        ["fmt"],
        ["build", "--locked", "--release", "--example", "horizon", "-j", "3"],
    ):
        subprocess.run(["cargo", "+1.99.1", *args], cwd=WORK, check=True)


def matched(path, archived):
    for ext in (".bin", ".bin.h"):
        if digest(path.with_suffix(ext)) != digest(archived.with_suffix(ext)):
            raise ValueError("different actions, hidden states or logits")
    games = read(path)
    for g, old in zip(games, read(archived), strict=True):
        suffix = g.pop("suffix")
        if g != old:
            raise ValueError("trajectory mismatch")
        if len(suffix) < len(g["bosses"]) or any(
            b not in suffix for b in g["bosses"].values()
        ):
            raise ValueError("boss missing from observed suffix")
        g["suffix"] = suffix
    return games


def tasks():
    audit_prefix("train")
    folder = ROOT / "train"
    if json.loads((folder / "config.json").read_text()) != [
        "train",
        *map(digest, [BINARY, *files()]),
        list(TRAIN),
    ]:
        raise ValueError("different collector or policy")
    for seed in TRAIN:
        for role in ROLES:
            name = f"{role}-{seed}.gz"
            yield role, seed, matched(folder / name, ARCHIVE / "train" / name)


def replay(jobs):
    actors = files()
    collect(
        ROOT / "train", actors[:2], TRAIN, "train", jobs, actor=BINARY, after=actors[2:]
    )
    print("Exact matches", sum(len(games) for _, _, games in tasks()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    if args.build:
        build()
    replay(args.jobs)
