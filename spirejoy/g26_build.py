"""Build a self-play runner from the existing public encoder and event recorder."""

import subprocess
from pathlib import Path

BUILD = Path("runs/g14/fast/build")
SOURCE = BUILD / "examples/scratch26.rs"
BIN = BUILD / "target/release/examples/scratch26"


def edit(src, a, b, val):
    start = src.index(a)
    return src[:start] + val + src[src.index(b, start) :]


def build():
    text = SOURCE.with_name("guide15.rs").read_text()
    text = text.replace('if d.act == 3 && v.room == "boss" {', "{", 1)
    text = text.replace(
        'json!({"boss":v.encounter_id,',
        'json!({"act":d.act,"room":v.room,"boss":v.encounter_id,',
    )
    text = text.replace("assert_eq!(h.len(), 256);", "assert_eq!(h.len(), 32);")
    text = text.replace(
        "let mut budget = if natural { [128usize; 2]",
        "let mut budget = if natural { [18usize, 36usize]",
    )
    text = edit(
        text,
        '                        if mode == "cal" {',
        "                    let c = if mode",
        "                    }\n",
    )
    text = text.replace(
        "let mut streams = rng ^",
        """let rng = rng ^ std::env::var("SPIRE_STREAM").unwrap_or_else(|_| "0".to_string()).parse::<u64>().unwrap().wrapping_mul(0x9e3779b97f4a7c15);
    let mut streams = rng ^""",
    )
    text = edit(text, "    fn rescale(", "    fn encode(", "")
    text = edit(
        text,
        '            if self.model["rotate"]',
        "            self.rows.push(json!([index, deck",
        Path("knowledge/scratch26.rs").read_text(),
    )
    text = text.replace(
        "            row: &sts2_e2e", "            _row: &sts2_e2e"
    ).replace("            net: &sts2_e2e", "            _net: &sts2_e2e")
    SOURCE.write_text(text)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", SOURCE], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "scratch26",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
