"""Deploy the learned relation memory only after exhaustive agreement with the teacher."""

import json
import subprocess
from pathlib import Path

import numpy as np

from g5_run import OUT
from g5_solo import prune
from g5_student import WEIGHTS
from kg_build import BUILD, replace
from kg_run import digest, inputs, write

SIM = BUILD / "target/release/examples/memory"
RULE = Path("knowledge/memory.rs")


def canonical(g):
    return {
        "sources": {
            s: [sorted(group) for group in v if group] for s, v in g["sources"].items()
        },
        "targets": g["targets"],
    }


def build(solo=False):
    name = "solo" if solo else "memory"
    binary = SIM.with_name(name)
    datafile = name + ".json"
    ex = BUILD / "examples"
    with np.load(WEIGHTS, allow_pickle=False) as data:
        # At this mapping the only group targets outside solo contexts are
        # three co-op entities. Verify the exact decoded result below.
        n = int(data["nsource"])
        frozen = {
            k: (v[:n] if solo and v.ndim else v).tolist() for k, v in data.items()
        }
        (ex / datafile).write_text(json.dumps(frozen, allow_nan=False))
    src = replace(
        (ex / "future.rs").read_text(),
        [
            (
                'serde_json::from_str(include_str!("links.json")).unwrap()',
                "crate::decode_memory()",
            ),
            (
                "let mut args: Vec<_> = std::env::args().collect();",
                """let mut args: Vec<_> = std::env::args().collect();
       if args.len()==2 && args[1]=="--relations" {
           println!("{}",decode_memory());
           return Ok(());
       }""",
            ),
        ],
    )
    if "links.json" in src or "graph.json" in src:
        raise ValueError("embedded edge table")
    path = ex / (name + ".rs")
    path.write_text(
        src
        + RULE.read_text().replace(
            'include_str!("memory.json")', f'include_str!("{datafile}")'
        )
    )
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            name,
            "--release",
            "--offline",
            "--locked",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )
    graph = json.loads(subprocess.check_output([binary, "--relations"]))
    if canonical(graph) != canonical(prune(inputs()) if solo else inputs()):
        raise ValueError("relation memory changed")
    write(
        OUT / (name + "-check.json"),
        {
            "deploy": digest(binary),
            "decoder": digest(RULE),
            "weights": digest(ex / datafile),
            "verified_groups": sum(len(x) for x in graph["sources"].values()),
        },
    )
    print(digest(binary), len(graph["sources"]))


if __name__ == "__main__":
    build()
    build(True)
