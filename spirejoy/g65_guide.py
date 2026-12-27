"""Development search. Reuse root scores by live card instance and target within one turn."""

import subprocess

from g39_build import WORK, one
from g64_mix import patch as parent

BIN = WORK / "target/release/examples/horizon65"


def patch(src):
    t = one(
        parent(src),
        "slot:u64,salt:u64)->i32",
        "slot:u64,salt:u64,rank:&[(u32,Option<u8>,f32)])->i32",
    )
    t = one(t, "seed,cfg,slot as u64,salt)", "seed,cfg,slot as u64,salt,&rank)")
    t = one(t, "fn table51(root:", "fn table51(z:&[f32],root:")
    t = one(t, "table51(cs,d,seed,cfg)", "table51(z,cs,d,seed,cfg)")
    t = one(t, "table51(&alt,d,seed,cfg)", "table51(z,&alt,d,seed,cfg)")
    t = one(
        t,
        "let mut values=vec![];\n    for _ in 0..cfg[0]{",
        r"""
    let mut rank=Vec::new();
    if matches!(cfg[6],13|14) {
        assert_eq!(cfg[7],4);
        for (members,&score) in d.members.iter().zip(z) {
            for &m in members {
                if let Ok(sts2_core::Action::PlayCard{hand_index,target})=bridge_action(&d.actions[m]){
                    let uid=root.player.hand[hand_index as usize].get();
                    rank.push((uid,target,if cfg[6]==13 {score}else{-score}));
                }
            }
        }
    }
    let mut values=vec![];
    for _ in 0..cfg[0]{""",
    )
    return one(
        t,
        "let mut end=None;\n        let mut pick=None;",
        r"""
        if slot==0 && first.is_none() && !rank.is_empty(){
            let mut choice=None;
            let mut best=f32::NEG_INFINITY;
            for op in &legal{
                if let Action::PlayCard{hand_index,target}=op{
                    let uid=w.player.hand[*hand_index as usize].get();
                    for &(id,aim,score) in rank{
                        if id==uid && aim==*target && score>best{
                            best=score;
                            choice=Some(op.clone());
                        }
                    }
                }
            }
            if let Some(op)=choice{action=op;continue;}
        }
        let mut end=None;
        let mut pick=None;""",
    )


if __name__ == "__main__":
    f = WORK / "examples/horizon65.rs"
    f.write_text(patch(f.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "horizon65",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
