"""Scale only the recorded search contribution. Keep the projected probe even at zero."""

import subprocess

from g39_build import WORK, one
from g143_runner import patch as previous

BIN = WORK / "target/release/examples/roll145"


def patch(source):
    s = previous(source)
    for a, b in (
        ("ablation142,46|47|48|49", "ablation142,46|47|48|49|50|51|52"),
        ("ablation142,46|49", "ablation142,46|49|50|51|52"),
        ("if ablation142==49 {", "if (49..=52).contains(&ablation142) {"),
        (
            "*value+=scale*gain122*offset",
            """let mult145=match ablation142{50=>0.0,51=>0.5,52=>1.5,_=>1.0};
         *value+=mult145*scale*gain122*offset""",
        ),
    ):
        s = one(s, a, b)
    return s


if __name__ == "__main__":
    dst = WORK / "examples/roll145.rs"
    dst.write_text(patch(dst.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll145",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
