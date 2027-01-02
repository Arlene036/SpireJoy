"""Inject graph features before the last attention block in the research runner only."""

import subprocess

from g39_build import WORK, one
from g122_runner import patch as previous

BIN = WORK / "target/release/examples/roll138"


def patch(source):
    s = previous(source)
    s = one(
        s,
        "pub rows: Vec<Value>,\n        model: Value,",
        "pub rows: Vec<Value>,\n        pub plain138: Vec<Value>,\n        model: Value,",
    )
    s = one(
        s,
        "rows: vec![],\n                model,",
        "rows: vec![],\n                plain138: vec![],\n                model,",
    )
    s = one(
        s,
        '"kg":kg.rows,"picks":picks,',
        '"kg":kg.rows,"plain138":kg.plain138,"picks":picks,',
    )
    return one(
        s,
        "let raw = z.clone();",
        """// Log the plain network as well as the contextual network at the same state.
            self.plain138.push(json!([index, z]));
            if !self.model["input138"].is_null() && x.iter().flatten().any(|&v| v!=0.) {
                assert!(self.model["context39"].is_null());
                let w:[[f32;32];10]=serde_json::from_value(self.model["input138"].clone()).unwrap();
                assert!(w.iter().flatten().all(|x|x.is_finite()));
                *z=_net.graph39(_row,&x,&w).unwrap().0;
            }
            let raw = z.clone();""",
    )


if __name__ == "__main__":
    dst = WORK / "examples/roll138.rs"
    dst.write_text(patch(dst.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll138",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
