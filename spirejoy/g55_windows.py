"""Log all legal combat options and optionally swap planning only in fork suffixes."""

import subprocess

from g39_build import WORK, one
from g54_runner import patch as base

BIN = WORK / "target/release/examples/windows55"


def patch(src):
    text = one(
        base(src),
        "let mut probes51=vec![];",
        "let mut probes51=vec![]; let mut windows55=vec![];",
    )
    text = one(
        text,
        'result["trace54"]=json!(trace);',
        'result["trace54"]=json!(trace); result["windows55"]=json!(windows55);',
    )
    text = one(text, "let cfg51:Vec<i32>", "let mut cfg51:Vec<i32>")
    text = one(
        text,
        "        let check51=",
        r"""
        if path.first.is_some(){
            match std::env::var("SPIRE_SUFFIX55").unwrap_or_else(|_|"one".into()).as_str(){
                "one"=>{},
                "two"=>DISCOUNT54.set(50),
                "off"=>cfg51[0]=0,
                _=>panic!("unknown intervention")
            }
        }
        let check51=""",
    )
    return one(
        text,
        '                    if std::env::var_os("SPIRE_ROUTES47").is_some(){',
        r"""
                    if trace54 && d.dtype==1 {
                        let layout=&self.build.header().layout;
                        let cards:Vec<_>=row.cls_tok.iter().map(|&tok|
                            row.cat[tok as usize * layout.n_cat + layout.main_col]).collect();
                        windows55.push(json!([writer.count, cards, row.cls_kind, z, c]));
                    }
                    if std::env::var_os("SPIRE_ROUTES47").is_some(){""",
    )


if __name__ == "__main__":
    path = WORK / "examples/windows55.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "windows55",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
