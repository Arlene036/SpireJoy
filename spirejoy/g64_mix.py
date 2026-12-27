"""Policy-independent planning controls. Preserve the default rollout exactly."""

import subprocess

from g39_build import WORK, one
from g63_mix import patch as parent

BIN = WORK / "target/release/examples/horizon64"


def patch(src):
    # Modes 10 and 11 charge next turn's threat once if play continues.
    # Modes 11 and 12 visit distinct second actions before sampling repeats.
    t = one(
        parent(src),
        "a:&sts2_core::Action,mut rng:u64,cfg:&[i32])->i32",
        "a:&sts2_core::Action,mut rng:u64,cfg:&[i32],slot:u64,salt:u64)->i32",
    )
    t = one(t, "for _ in 0..cfg[1]{", "let salt=rng; for slot in 0..cfg[1]{")
    t = one(t, "try51(&w,a,seed,cfg)", "try51(&w,a,seed,cfg,slot as u64,salt)")
    t = one(t, "let mut first=None;", "let mut first=None; let mut debit=0;")
    t = one(
        t,
        "threat=threat56(&w);",
        """threat=threat56(&w);
                if matches!(cfg[6],10|11) && cfg[7]==4{
                    debit=cfg[2]*threat;
                }""",
    )
    t = one(t, "(value-q)*extra/100", "(value-q-debit)*extra/100")
    return one(
        t,
        "let mut end=None;\n        let mut pick=None;",
        r"""
        if count==1 && first.is_none() && matches!(cfg[6],11|12) && cfg[7]==4 {
            // Same random permutation per world and menu length.
            let mut options:Vec<_>=legal.iter().filter(|v|!matches!(v,
                Action::DrinkPotion{..}|Action::UsePotion{..}|Action::EndTurn)).collect();
            if !options.is_empty(){
                let mut prng=salt;
                for i in (1..options.len()).rev(){
                    let j=next(&mut prng) as usize % (i+1);
                    options.swap(i,j);
                }
                action=options[slot as usize % options.len()].clone();
                continue;
            }
        }
        let mut end=None;
        let mut pick=None;""",
    )


if __name__ == "__main__":
    f = WORK / "examples/horizon64.rs"
    f.write_text(patch(f.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "horizon64",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
