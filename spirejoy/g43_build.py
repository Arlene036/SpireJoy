"""Use the existing practice simulator with one factual and four new streams."""

import subprocess

from g34_build import BUILD, TARGET

BIN = BUILD / "target/release/examples/scratch43"


def build():
    text = TARGET.read_text()
    needle = '"sweep" => 0..3,'
    if text.count(needle) != 1 or "r.rng" not in text:
        raise ValueError("unexpected sweep runner")
    # The practice simulator starts the branch's removal counter at zero.
    # Preserve the prefix so the factual check covers the entire run.
    for old, new in [
        ("struct Root {", "struct Root {\n    removals: usize,"),
        (
            "rng: path.rng,",
            "removals,\n                                    rng: path.rng,",
        ),
        (
            'end["fork"] =',
            'end["removals"] = json!(r.removals + end["removals"].as_u64().unwrap() as usize);\n                end["fork"] =',
        ),
    ]:
        if text.count(old) != 1:
            raise ValueError(old)
        text = text.replace(old, new)
    TARGET.with_name("scratch43.rs").write_text(
        text.replace(needle, '"sweep" => 0..5,')
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "scratch43",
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
