"""All legal options, two shared policy streams, up to three complete encounters.

Main games always finish. Truncated children have no win or terminal reward.
Only the main game's on-policy decisions can enter PPO.
"""

import argparse
import json
import subprocess
from pathlib import Path

from delta_collect import DEV as PREVIOUS
from delta_collect import FRESH, actors
from delta_collect import ROOT as OLD
from horizon_collect import WORK
from v9_collect import ROLES, TEST, collect, digest, read

ROOT = Path("runs/stride")
TRAIN = range(96898000, 96898064)
DEV = range(96899000, 96899064)
BINARY = WORK / "target/release/examples/stride"
SOURCE = WORK / "examples/horizon.rs"
PIN = "e1fb3b038a493f4f5bc31dd864949030d042707f0edf395e9759f85c5b7bb0f2"


def build():
    if digest(SOURCE) != PIN:
        raise ValueError("unexpected observer source")
    src = SOURCE.read_text()
    for a, b in [
        (
            "let stream = next(&mut streams);",
            """let stream = next(&mut streams);
            // Advance all streams exactly as the complete observer does.
            if rep >= 2 { continue; }""",
        ),
        (
            "match step {\n                Step::Terminal(t) => {",
            """if path.first.is_some() {
                let completed = path.history.fights.len() - prefix
                    - usize::from(path.history.current.is_some());
                if completed >= 3 || matches!(step, Step::Terminal(_)) {
                    if let Step::Terminal(t) = &step {
                        assert!(matches!(t.outcome, "won" | "lost"), "{:?}", t.error);
                    }
                    assert!(completed <= 3);
                    writer.finish(false)?;
                    return Ok(json!({"end":writer.count,
                        "suffix":path.history.fights.values().skip(prefix).take(completed).collect::<Vec<_>>()}));
                }
            }
            match step {
                Step::Terminal(t) => {""",
        ),
        (
            "let (row, z, h) = self.policy(&d, &path.env, &mut path.cache);",
            """let (row, z, h) = self.policy(&d, &path.env, &mut path.cache);
                    // The child emits events only. No PPO rows for truncated games.
                    if path.first.is_some() {
                        step = path.history.advance(&mut path.env, Some(draw(&z, &mut path.rng)));
                        continue;
                    }""",
        ),
    ]:
        if src.count(a) != 1:
            raise ValueError("instrumentation mismatch")
        src = src.replace(a, b)
    dest = WORK / "examples/stride.rs"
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
            "stride",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


def verify_panel(folder, starts):
    expected = ["train", *map(digest, [BINARY, *actors()]), list(starts)]
    if json.loads((folder / "config.json").read_text()) != expected:
        raise ValueError("unexpected collection")
    if {f.name for f in folder.glob("*.gz")} != {
        f"{role}-{s}.gz" for role in ROLES for s in starts
    }:
        raise ValueError("missing opening")


def parity():
    starts = FRESH[:1]
    collect_set(ROOT / "check", starts, 2)
    n = 0
    for role in ROLES:
        path = Path(f"{role}-{starts[0]}.gz")
        original, *long = read(OLD / "train" / path)
        main, *short = read(ROOT / "check" / path)
        match = {tuple(g["fork"]): g["suffix"][:3] for g in long if g["fork"][2] < 2}
        if (
            main != original
            or len(short) != len(match)
            or {tuple(g["fork"]): g["suffix"] for g in short} != match
        ):
            raise ValueError("truncation changed an observed trajectory")
        n += len(short)
    print("Verified exact natural runs and truncated event lists", n, flush=True)


def collect_set(folder, starts, jobs):
    b, c, d = actors()
    collect(folder, [b, c], starts, "train", jobs, actor=BINARY, draft=d)
    verify_panel(folder, starts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--jobs", type=int, default=8)
    cfg = p.parse_args()
    if cfg.build:
        build()
    zones = [TRAIN, DEV, TEST, PREVIOUS, FRESH]
    if len(set().union(*zones)) != sum(map(len, zones)):
        raise ValueError("overlap")
    parity()
    collect_set(ROOT / "train", TRAIN, cfg.jobs)
