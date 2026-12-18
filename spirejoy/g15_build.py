"""Build an isolated greedy evaluator with the same conditional decoder as training."""

import subprocess
from pathlib import Path

from g7_build import replace
from g14_accel import BUILD

BIN = BUILD / "target/release/examples/guide15"
SOURCE = BUILD / "examples/guide15.rs"


def build():
    base = SOURCE.with_name("split14.rs").read_text()
    fn = Path("knowledge/guide15.rs").read_text()
    src = (
        base[: base.index("    fn split14(")] + fn + base[base.index("    fn mix12(") :]
    )
    SOURCE.write_text(
        replace(
            src,
            [
                (
                    "split14(offers, &x, &raw, z, &self.model);",
                    "guide15(&self.graph, offers, &x, &raw, z, &self.model);",
                )
            ],
        )
    )
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", SOURCE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            "guide15",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
