"""Compose the paired fork sampler with learned graph messages and the training partition."""

import subprocess
from pathlib import Path

from g15_build import SOURCE as DECODE
from g17_refresh import BUILD, replace
from g17_refresh import SRC as FORK

SOURCE = BUILD / "examples/relearn21.rs"
BIN = BUILD / "target/release/examples/relearn21"
MASS = Path("knowledge/partition21.rs")


def source():
    prefix = FORK.read_text().split("mod prior {")[0]
    graph = DECODE.read_text().split("mod prior {")[1]
    graph = replace(
        graph,
        [
            (
                "        order: Vec<(u32, String, usize)>,",
                "        pub order: Vec<(u32, String, usize)>,",
            ),
            ("    fn guide15(", MASS.read_text() + "\n    fn guide15("),
            (
                "if active {\n            for (i, value)",
                """if active {
             let old_max=log_mass(raw, mapped, old_max);
             let new_max=log_mass(z, mapped, new_max);
             for (i, value)""",
            ),
        ],
    )
    return prefix + "mod prior {" + graph


if __name__ == "__main__":
    SOURCE.write_text(source())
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
            "relearn21",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )
