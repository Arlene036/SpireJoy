"""Build a private rollout binary. Keep existing simulations reproducible."""

import subprocess
from pathlib import Path

from kg_build import BUILD, CHECKED, PRIOR, digest, replace
from kg_rank import RULE

BIN = CHECKED.with_name("future")
SUPPORT = Path("knowledge/support.rs")


def build():
    base = (BUILD / "examples/g4guard.rs").read_text().split("mod prior {")[0]
    base = replace(
        base,
        [
            (
                "kg.apply(writer.count, &offers, &mut z);",
                """let raw=z.clone();
        kg.apply(writer.count, &offers, &mut z, d.act);
        rank_only(&raw,&mut z,&offers,mode=="cal");""",
            )
        ],
    )
    src = replace(
        PRIOR.read_text(),
        [
            ("lambda: f32,", "mode: String,"),
            (
                """let lambda = std::env::var("SPIRE_K")
            .unwrap_or_default()
            .parse::<f32>()
            .unwrap_or(0.);
        assert!(lambda.is_finite() && (0.0..=4.0).contains(&lambda));""",
                """let mode=std::env::var("SPIRE_GUIDE").unwrap_or_else(|_| "off".to_owned());""",
            ),
            ("            lambda,", "            mode,"),
            ("z: &mut [f32])", "z: &mut [f32], act:u8)"),
            (
                "self.rows.push",
                "dose(&self.mode, act, &self.graph, &deck, offers, &mut values); self.rows.push",
            ),
            ("self.lambda * k", "k"),
        ],
    )
    path = BUILD / "examples/future.rs"
    path.write_text(
        base + "mod prior {\n" + src + SUPPORT.read_text() + "\n}\n" + RULE.read_text()
    )
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--example",
            "future",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )
    print(digest(BIN))


if __name__ == "__main__":
    build()
