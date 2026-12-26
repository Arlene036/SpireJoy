"""Replay the exact public reward menu before switching only the combat actor."""

import subprocess

from g34_build import BUILD, TARGET
from g39_build import one
from g44_runner import patch as route
from g45_runner import EXT

BIN = BUILD / "target/release/examples/paired46"


def patch(src):
    src = route(src)
    # The suffix actor has the identical build net in both build slots.
    # The prefix actor has no separate draft slot, including on replay stream 0.
    src = one(
        src,
        "row.is_combat && d.dtype==dt::COMBAT_CHOICE {",
        "self.draft.is_some() && row.is_combat && d.dtype==dt::COMBAT_CHOICE {",
    )
    src = one(
        src,
        "        (row, z, h)",
        """        let mut z=z;
        if self.draft.is_some() && d.dtype==1 {turn45(&row,&mut z);}
        (row,z,h)""",
    )
    src = one(
        src,
        '"sweep" => 0..5,',
        '"sweep" => if std::env::var_os("SPIRE_REPLICA46").is_some(){0..9}else{0..5},',
    )
    src = one(
        src,
        "let mut end = after.as_ref().unwrap_or(&actor).simulate(",
        """let runner=if rep==0 {&actor}else{after.as_ref().unwrap_or(&actor)};
                let mut end = runner.simulate(""",
    )
    src = one(
        src,
        "    let natural = actor.simulate",
        """    assert!(actor.draft.is_none());
    let natural = actor.simulate""",
    )
    return src + EXT.split("fn draft45(")[0]


def build():
    path = TARGET.with_name("paired46.rs")
    path.write_text(patch(TARGET.with_name("scratch44.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "paired46",
            "--release",
            "--locked",
            "--offline",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
