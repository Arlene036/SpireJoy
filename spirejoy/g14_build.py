"""A greedy decoder in the private simulator. Leave existing runners untouched."""

import subprocess
from pathlib import Path

from g7_build import replace
from g7_forks import build as compile_replay
from g10_run import WORK
from g12_build import BIN as MIXER

BIN = MIXER.with_name("split14")
REPLAY = MIXER.with_name("choice14")


def build():
    pattern = "mix12(&x, &raw, z, &self.model);"
    p = WORK / "examples/split14.rs"
    src = replace(
        (WORK / "examples/mixer12.rs").read_text(),
        [
            ("fn mix12(", Path("knowledge/split14.rs").read_text() + "\nfn mix12("),
            (pattern, pattern + "\nsplit14(offers, &x, &raw, z, &self.model);"),
        ],
    )
    p.write_text(src)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", p], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            BIN.name,
            "-j",
            "2",
        ],
        check=True,
        cwd=WORK,
    )
    compile_replay(BIN.name, REPLAY.name, root=WORK)


if __name__ == "__main__":
    build()
