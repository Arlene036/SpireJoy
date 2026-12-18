"""Compile only the offline policy runner in the existing private simulator copy."""

import subprocess
from pathlib import Path

from g7_build import replace
from g10_run import WORK

BIN = WORK / "target/release/examples/mixer12"


def build():
    p = WORK / "examples/mixer12.rs"
    src = replace(
        (WORK / "examples/message10.rs").read_text(),
        [
            (
                "fn edge_weights(",
                Path("knowledge/mixer12.rs").read_text() + "\nfn edge_weights(",
            ),
            (
                "            let delta: Vec<_> = z.iter().zip(&raw)",
                "            if scale!=0. {mix12(&x,&raw,z,&self.model);}\n            let delta: Vec<_> = z.iter().zip(&raw)",
            ),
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
            "mixer12",
            "-j",
            "2",
        ],
        check=True,
        cwd=WORK,
    )


if __name__ == "__main__":
    build()
