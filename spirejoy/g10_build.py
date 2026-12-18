"""Compile the early adapter in a private simulator copy."""

import shutil
import subprocess
from pathlib import Path

from g7_build import ENGINE, NET, replace
from g7_build import WORK as SOURCE
from g10_run import OUT, WORK


def build():
    edit = OUT / "engine"
    if not edit.exists():
        shutil.copytree(ENGINE, edit, symlinks=True)
    if (edit / NET).samefile(ENGINE / NET):
        raise RuntimeError("isolated engine required")
    (WORK / "examples").mkdir(exist_ok=True, parents=True)
    for f in ("Cargo.toml", "Cargo.lock", "examples/solo.json"):
        shutil.copyfile(SOURCE / f, WORK / f)
    text = replace(
        (ENGINE / NET).read_text(),
        [
            (
                "impl E2eNet {",
                Path("knowledge/message10.rs").read_text() + "\nimpl E2eNet {",
            ),
            (
                "        gain: f32,\n    ) -> Result<(Vec<f32>, Vec<f32>), String>",
                """        gain: f32,
        links: &[Vec<[bool;2]>],
        weights: &[[f32;256];4],
        power: f32,
    ) -> Result<(Vec<f32>, Vec<f32>), String>""",
            ),
            (
                "            if i + 1 == nl {\n                assert_eq!(self.d, 256);",
                """            if i+2 == nl {
                assert_eq!(self.d,256);
                messages(&mut x,&ix.vis,&ix.cls_pos,links,weights,power);
            }
            if i + 1 == nl {
                assert_eq!(self.d, 256);""",
            ),
        ],
    )
    (edit / NET).write_text(text)
    path = WORK / "examples/message10.rs"
    path.write_text(
        replace(
            (SOURCE / "examples/gated8.rs").read_text(),
            [
                (
                    "fn encode(graph:",
                    Path("knowledge/links10.rs").read_text() + "\nfn encode(graph:",
                ),
                (
                    "*z = net.forward_with_relations(row, &residual, scale).unwrap().0;",
                    """let power=self.model["gain"].as_f64().unwrap_or(0.) as f32;
                let edges=links(&self.graph,&deck,offers,&row.sec,&row.cat);
                *z = net.forward_with_relations(row,&residual,scale,&edges,&edge_weights(&self.model),power).unwrap().0;""",
                ),
            ],
        )
    )
    subprocess.run(
        ["rustfmt", "+1.99.1", "--edition", "2021", path, edit / NET], check=True
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--example",
            "message10",
            "-j",
            "5",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
