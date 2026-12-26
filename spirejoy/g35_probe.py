"""Keep the original run intact. Switch only the actor inside cloned hard encounters."""

import json
import os
import subprocess
import sys

from g26_eval import STREAM
from g32_build import BUILD, TARGET
from g32_probe import validate
from g35_design import PRE

BIN = BUILD / "target/release/examples/probe35"
REPEATS = 6


def build():
    src = TARGET.read_text()
    for a, b in (
        (
            "let mut batches = BTreeMap::new();",
            """
        let challenger = if let Some(folder)=std::env::var_os("SPIRE_CHALLENGE35") {
            let dir=std::path::PathBuf::from(folder);
            Some(Actor {
                build:E2eNet::from_bytes(&std::fs::read(dir.join("build.e2ew"))?).unwrap(),
                combat:E2eNet::from_bytes(&std::fs::read(dir.join("combat.e2ew"))?).unwrap(),
                draft:None,replay_root:None,
            })
        } else {None};
        let mut batches = BTreeMap::new();""",
        ),
        (
            "let t = self.practice(",
            """let player=if i==0 { self } else { challenger.as_ref().unwrap_or(self) };
        let t=player.practice(""",
        ),
    ):
        if src.count(a) != 1:
            raise ValueError(a)
        src = src.replace(a, b)
    path = TARGET.with_name("probe35.rs")
    path.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "probe35",
            "--offline",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


def replay(hero, start, path, repeats=REPEATS, actor=PRE):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPIRE_")}
    env.update(
        VECLIB_MAXIMUM_THREADS="1",
        SPIRE_REHEARSE=str(repeats + 1),
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(actor / "edges.json"),
        SPIRE_CHALLENGE35=str(path),
    )
    g = json.loads(
        subprocess.check_output(
            [
                BIN,
                actor / "build.e2ew",
                actor / "combat.e2ew",
                hero,
                str(start),
                "cal",
                "-",
            ],
            env=env,
            timeout=150,
        )
    )
    validate(g, repeats + 1)
    return g


if __name__ == "__main__":
    if sys.argv[1] != "build":
        raise ValueError("expected build")
    build()
