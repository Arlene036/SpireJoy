"""Scale draft logits after the graph adjustment, before sampling and tracing."""

import subprocess

from g34_build import BUILD
from g34_build import TARGET as SOURCE

TARGET = SOURCE.with_name("scratch38.rs")
BIN = BUILD / "target/release/examples/scratch38"


def patch(src):
    line = 'let c = if mode == "eval" || mode == "panel" {'
    if src.count(line) != 1:
        raise ValueError("unexpected sampling path")
    return src.replace(
        line,
        """
    if d.dtype == dt::CARD_REWARD {
        let temperature=std::env::var("SPIRE_DRAFT38").map_or(1., |v|v.parse::<f32>().unwrap());
        assert!(temperature.is_finite() && temperature >= 1.);
        for value in &mut z { *value /= temperature; }
    }
    """
        + line,
    )


def build():
    TARGET.write_text(patch(SOURCE.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TARGET], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "scratch38",
            "--locked",
            "--offline",
            "--release",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
