"""Complete stochastic episodes with broad reward menus and rare combat exploration.

Each saved row contains the legal logits after applying its collection temperature.
No fork position, hidden future, card name or intervention label enters the actor.
"""

import argparse
import json
import subprocess
from pathlib import Path

from horizon_collect import WORK
from stride_collect import PIN, SOURCE, actors
from stride_data import FIT, HOLD
from v9_collect import CAL, PANEL, ROLES, TEST, collect, digest

ROOT = Path("runs/prism")
BINARY = WORK / "target/release/examples/prism"
FRESH = range(97000000, 97000048)
TRAIN = tuple(FIT) + tuple(FRESH)
DEV = range(97010000, 97010064)
DRAFT_TEMP = 2.5
COMBAT_TEMP = 5.0
PERIOD = 128


def build():
    if digest(SOURCE) != PIN:
        raise ValueError("expected the pinned full observer")
    code = SOURCE.read_text()
    replacements = [
        (
            "let mut picks = vec![];",
            """let mut picks = vec![];
        let mut heated = vec![];
        let mut phase = path.rng ^ 0xa27d87b6ca14233;
        let mut fights_at_decision = vec![];""",
        ),
        (
            '"picks":picks,',
            '"heated":heated,"fights_at_decision":fights_at_decision,"picks":picks,',
        ),
        (
            "let (row, z, h) = self.policy(&d, &path.env, &mut path.cache);",
            f"""let (row, mut z, h) = self.policy(&d, &path.env, &mut path.cache);
                    assert!(path.first.is_none() && mode=="train");
                    let rate = if d.dtype==dt::CARD_REWARD {{
                        {DRAFT_TEMP}f32
                    }} else if row.is_combat && next(&mut phase).is_multiple_of({PERIOD}) {{
                        heated.push(writer.count);
                        {COMBAT_TEMP}f32
                    }} else {{ 1.0f32 }};
                    for v in &mut z {{ *v /= rate; }}
                    fights_at_decision.push(if row.is_combat {{path.history.current}} else {{None}});""",
        ),
        ('"train" | "confirm" => visits[i] as u64,', '"train" | "confirm" => 0,'),
        ("[128usize; 2]", "[usize::MAX; 2]"),
    ]
    for a, b in replacements:
        if code.count(a) != 1:
            raise ValueError("unexpected collector source")
        code = code.replace(a, b)
    path = WORK / "examples/prism.rs"
    path.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "prism",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


def verify(folder=ROOT / "train", starts=TRAIN, *, ready=True):
    zones = [
        tuple(starts),
        tuple(DEV),
        tuple(HOLD),
        tuple(CAL),
        tuple(PANEL),
        tuple(TEST),
    ]
    if len(set().union(*zones)) != sum(map(len, zones)):
        raise ValueError("split overlap")
    expected = ["train", *map(digest, [BINARY, *actors()]), list(starts)]
    if json.loads((folder / "config.json").read_text()) != expected:
        raise ValueError("different initial actor or simulator")
    if ready:
        for ext in [".gz", ".bin", ".bin.h"]:
            if {p.name for p in folder.glob("*" + ext)} != {
                f"{k}-{s}{ext}" for k in ROLES for s in starts
            }:
                raise ValueError("incomplete episodes")
    return expected


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--build", action="store_true")
    cli.add_argument("--jobs", type=int, default=2)
    args = cli.parse_args()
    if args.build:
        build()
    b, c, d = actors()
    collect(ROOT / "train", [b, c], TRAIN, "train", args.jobs, actor=BINARY, draft=d)
    verify()
