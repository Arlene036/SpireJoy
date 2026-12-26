"""Add an action-independent-of-parameters planning offset before sampling."""

import subprocess

from g39_build import WORK, one
from g56_runner import patch as base

BIN = WORK / "target/release/examples/mix56"


def patch(src):
    s = base(src)
    s = one(
        s,
        '                    let c = if mode == "eval" || mode == "panel" {',
        r"""
                    let soft56=cfg51[7]==4 && row.is_combat && z.len()>1 && cfg51[0]>0;
                    if soft56 {
                        let v=d.combat.as_ref().unwrap();
                        let (_,s)=probe51(&path.env,&d,&z,writer.count,&cfg51,check51);
                        let sums:Vec<i32>=(0..z.len()).map(|i|s.iter().map(|r|r[i]).sum()).collect();
                        let best=*sums.iter().max().unwrap();
                        for (i,value) in z.iter_mut().enumerate(){
                            let offset=(sums[i]-best) as f32/(s.len() as f32*12.);
                            *value+=offset.max(-9.);
                        }
                        probes51.push(json!([writer.count,v.fight,v.turn,d.dtype,d.act,s,null,null]));
                    }
                    let c = if mode == "eval" || mode == "panel" {""",
    )
    return one(
        s,
        "let c=if row.is_combat && z.len()>1 && cfg51[0]>0 {",
        "let c=if !soft56 && row.is_combat && z.len()>1 && cfg51[0]>0 {",
    )


if __name__ == "__main__":
    p = WORK / "examples/mix56.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "mix56",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
