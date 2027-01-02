"""Scale only combat choice prompts. Keep blind worlds, score tables and action RNG."""

import subprocess

from g39_build import WORK, one
from g139_runner import patch as previous

BIN = WORK / "target/release/examples/roll140"


def patch(source):
    s = one(
        previous(source),
        "let gains122=match cfg51.len(){",
        """
    let prompts140=cfg51[6]==46;
    if prompts140 {assert_eq!(cfg51.len(),8); cfg51[6]=35;}
    let gains122=match cfg51.len(){""",
    )
    return one(
        s,
        "*value+=gain122*offset.max(-9.);",
        """
    let scale=if prompts140 && d.dtype==dt::COMBAT_CHOICE {0.25} else {1.};
    *value+=scale*gain122*offset.max(-9.);""",
    )


if __name__ == "__main__":
    dst = WORK / "examples/roll140.rs"
    dst.write_text(patch(dst.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll140",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
