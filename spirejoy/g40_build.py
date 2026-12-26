"""Isolated suffix trainer. No changes to the evaluation runner or the base engine."""

import subprocess

from g39_build import WORK, one

BIN = WORK / "target/release/examples/scratch40"


def patch(text):
    text = one(
        text,
        "let mut schedule = path.rng",
        """
    let mut boundary = None;
    let salt = std::env::var("SPIRE_SUFFIX40").unwrap().parse::<u64>().unwrap();
    let mut schedule = path.rng""",
    )
    text = one(
        text,
        "return Ok(result);",
        """
    result["boundary"] = json!(boundary);
    return Ok(result);""",
    )
    return one(
        text,
        "let (row, mut z, h) = self.policy(&d, &path.env, &mut path.cache);",
        """
    let actor = if d.act >= 2 {
        if boundary.is_none() {
            assert!(d.act == 2 && mode == "cal" && !probe && reps == 0 && retries == 0);
            boundary = Some(writer.count);
            path.rng ^= salt.wrapping_mul(0x9e3779b97f4a7c15);
        }
        visitor.as_ref().unwrap()
    } else {
        assert!(boundary.is_none());
        self
    };
    let (row, mut z, h) = actor.policy(&d, &path.env, &mut path.cache);""",
    )


def build():
    d = WORK / "examples"
    runner = d / "scratch40.rs"
    runner.write_text(patch((d / "scratch39.rs").read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", runner], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "scratch40",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
