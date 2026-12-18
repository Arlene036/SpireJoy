"""Embed the exact solo graph. The learned readout is a separate runtime file."""

import json
import subprocess
from pathlib import Path

from g5_solo import prune
from kg_build import BUILD, CHECKED, PRIOR, digest, links, replace
from kg_rank import RULE

BIN = CHECKED.with_name("relate")
HEAD = Path("knowledge/relation.rs")


def build():
    ex = BUILD / "examples"
    (ex / "solo.json").write_text(json.dumps(prune(links()), sort_keys=True))
    base = (ex / "g4guard.rs").read_text().split("mod prior {")[0]
    base = replace(
        base,
        [
            (
                "kg.apply(writer.count, &offers, &mut z);",
                """let raw=z.clone();
        kg.apply(writer.count,&offers,&mut z,d.act);
        rank_only(&raw, &mut z,&offers, mode=="cal");""",
            )
        ],
    )
    src = PRIOR.read_text()
    src = (
        src[: src.index("let lambda =")]
        + """let model=std::env::var("SPIRE_RELATION").ok().map(|path|serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()).unwrap_or(Value::Null);
    """
        + src[src.index("Self {\n            graph:") :]
    )
    src = (
        src[: src.index("let mut values")]
        + """let deck: Vec<_>=self.order.iter().map(|(_,name,_)|name.as_str()).collect();
    let values=relation(&self.model,&self.graph,&deck,offers,act);
    """
        + src[src.index("self.rows.push") :]
    )
    src = replace(
        src,
        [
            ("lambda: f32,", "model: Value,"),
            ("            lambda,", "            model,"),
            ("links.json", "solo.json"),
            ("z: &mut [f32])", "z:&mut [f32],act:u8)"),
            ("self.lambda * k", "k"),
        ],
    )
    path = ex / "relate.rs"
    path.write_text(
        base + "mod prior {\n" + src + HEAD.read_text() + "\n}\n" + RULE.read_text()
    )
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--offline",
            "--locked",
            "--example",
            "relate",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )
    print(digest(BIN))


if __name__ == "__main__":
    build()
