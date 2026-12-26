"""Export a locked student-only or masked-search simulator, without modifying the game."""

import subprocess

from g39_build import WORK, one
from g51_runner import patch as generate

BIN = WORK / "target/release/examples/independent51"


def patch(src):
    return one(
        generate(src),
        "        fight49(&row,&mut z,d);",
        r"""
        if row.is_combat && z.len()>1 {
            match std::env::var("SPIRE_DIRECT51").as_deref(){
                Ok(scope)=>{
                    assert!(matches!(scope,"all"|"turn"|"limit"));
                    if scope!="turn" || d.dtype==1 {
                        PAIR49.with(|net|{
                            let m=net.as_ref().unwrap();
                            let v=m.combat.forward_row(&row).unwrap().0;
                            if scope=="limit" {m.apply(&mut z,v);} else {z=v;}
                        });
                    }
                }
                _=>fight49(&row,&mut z,d),
            }
        }""",
    )


if __name__ == "__main__":
    p = WORK / "examples/independent51.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "independent51",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
