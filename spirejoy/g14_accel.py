"""Optional macOS runner. Apply only to an isolated copy, never to the game or sampler."""

import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from g7_build import NET, replace
from g10_run import WORK
from g13_run import OUT as OLD
from g13_run import TEST as PREVIOUS
from g14_collect import OUT, ROLES, START, digest, read, weights, write

BASE = OUT / "fast"
BUILD = BASE / "build"
BIN = BUILD / "target/release/examples/split14"
REPLAY = BIN.with_name("choice14")
RESULT = Path("results/graph14-backend.json")

PRODUCT = """
        if n >= 12 {
            use ndarray::{ArrayView2, ArrayViewMut2, linalg::general_mat_mul};
            let a = ArrayView2::from_shape((n,ni), &x[..n*ni]).unwrap();
            let b = ArrayView2::from_shape((no,ni), &self.dense).unwrap();
            let mut c = ArrayViewMut2::from_shape((n,no), &mut y[..n*no]).unwrap();
            general_mat_mul(1., &a, &b.t(), 0., &mut c);
            if let Some(bias) = &self.bias {
                for row in y[..n*no].chunks_exact_mut(no) {
                    for (z,v) in row.iter_mut().zip(bias) { *z += v; }
                }
            }
            return;
        }
"""


def build():
    engine = BASE / "engine"
    if not engine.exists():
        shutil.copytree(WORK.parent / "engine", engine, symlinks=True)
    (BUILD / "examples").mkdir(parents=True, exist_ok=True)
    for name in (
        "Cargo.toml",
        "examples/split14.rs",
        "examples/choice14.rs",
        "examples/solo.json",
    ):
        shutil.copyfile(WORK / name, BUILD / name)
    shutil.copyfile("knowledge/accelerate14.lock", BUILD / "Cargo.lock")
    (BUILD / "build.rs").write_text(
        'fn main() { println!("cargo:rustc-link-lib=framework=Accelerate"); }\n'
    )
    manifest = NET.parent.parent / "Cargo.toml"
    for f in (manifest, NET):
        if (engine / f).samefile(WORK.parent / "engine" / f):
            raise ValueError("private engine required")

    def original(f):
        return (WORK.parent / "engine" / f).read_text()

    (engine / manifest).write_text(
        replace(
            original(manifest),
            [
                (
                    "[dependencies]\n",
                    '[dependencies]\nndarray={version="=0.17.2",features=["blas"]}\n',
                )
            ],
        )
    )
    stub = "    fn forward(&self, x: &[f32], n: usize, y: &mut [f32]) {"
    src = replace(
        original(NET),
        [
            ("struct Linear {", "struct Linear {\n    dense: Vec<f32>,"),
            ("Ok(Linear {", "Ok(Linear {\n            dense: w.to_vec(),"),
        ],
    )
    ix = src.index("        self.init(n, y);", src.index(stub))
    (engine / NET).write_text(src[:ix] + PRODUCT + src[ix:])
    subprocess.run(
        ["rustfmt", "+1.99.1", "--edition", "2021", engine / NET, BUILD / "build.rs"],
        check=True,
    )
    subprocess.run(
        ["cargo", "+1.99.1", "build", "--release", "--locked", "--examples", "-j", "2"],
        cwd=BUILD,
        check=True,
    )


def compare(job):
    h, s = job
    a, b, d = weights(START)
    ref = OLD / "paired"
    g = read(ref / f"{h}-{s}.gz")[0]
    data = json.loads(
        subprocess.check_output(
            [BIN, a, b, h, str(s), "trace-eval", "-", "--draft", d],
            env=dict(
                os.environ,
                SPIRE_RELATION=str(ref / "relation.json"),
                VECLIB_MAXIMUM_THREADS="1",
            ),
        )
    )
    old, new = g.pop("kg"), data.pop("kg")
    if g != data or len(old) != len(new):
        raise ValueError(("reference replay differs", h, s))
    error = max(
        float(np.max(np.abs(np.subtract(u[i], v[i]))))
        for u, v in zip(old, new, strict=True)
        for i in (3, 5)
    )
    if error > 0.003:
        raise ValueError("reference logits differ")
    return {"role": h, "menus": len(old), "max_error": error}


def check():
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(compare, [(h, s) for s in PREVIOUS[:6] for h in ROLES]))
    write(
        RESULT,
        {
            "sim": digest(BIN),
            "fork": digest(REPLAY),
            "source": digest(Path(__file__)),
            "lock": digest(BUILD / "Cargo.lock"),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    build()
    check()
