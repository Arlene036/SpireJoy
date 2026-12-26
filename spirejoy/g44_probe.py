"""Change only the post-episode diagnostic writer to keep every decision."""

import subprocess

from g39_build import WORK, one
from g44_runner import patch

BIN = WORK / "target/release/examples/full44"


def build():
    src = patch((WORK / "examples/scratch39.rs").read_text())
    (WORK / "examples/full44.rs").write_text(
        one(
            src,
            "let mut budget = if natural { [12usize, 20usize] } else { [4; 2] };",
            "let mut budget = remain;",
        )
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "full44",
            "--release",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
