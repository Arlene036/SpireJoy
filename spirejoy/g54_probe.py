"""Training binary. Score both horizons on identical decisions and blinded worlds."""

import subprocess

from g39_build import WORK, one
from g54_runner import patch as parent

BIN = WORK / "target/release/examples/pair54"


def patch(src):
    s = parent(src)
    s = one(
        s,
        "let mut probes51=vec![];",
        "let mut probes51=vec![]; let mut other54=vec![];",
    )
    s = one(
        s,
        "                        let use_it=match cfg51[7]{",
        r"""
                        if path.first.is_none() && d.act>=min54 {
                            let extra=DISCOUNT54.get();
                            assert!(matches!(extra,0|50));
                            DISCOUNT54.set(50-extra);
                            let (_,t)=probe51(&path.env,&d,&z,writer.count,&cfg51,check51);
                            DISCOUNT54.set(extra);
                            other54.push(json!([writer.count,extra,t]));
                        }
                        let use_it=match cfg51[7]{""",
    )
    return one(
        s,
        'result["probes51"]=json!(probes51);',
        'result["other54"]=json!(other54); result["probes51"]=json!(probes51);',
    )


if __name__ == "__main__":
    p = WORK / "examples/pair54.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "pair54",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
