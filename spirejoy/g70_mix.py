"""Experiment with multiple continuations from one public combat search node."""

import subprocess

from g39_build import WORK, one
from g69_mix import RANK
from g69_mix import patch as previous

BIN = WORK / "target/release/examples/roll70"

MORE = r"""
// Estimate favorable play conditional on a possible world, with common random
// numbers across root actions. Never consult the real order on a suffix.
fn multi70(mut state:Option<sts2_core::CombatState>,cfg:&[i32],seed:u64)->i32{
    use sts2_core::Action;
    let mut result=0;
    let gamma=DISCOUNT54.get();
    let mut factor=gamma*100;
    let mut stream=seed;
    let width=if cfg[6]==30 {1}else{3};
    for _ in 0..2 {
        let Some(w)=state.take() else {break;};
        let legal=sts2_core::legal_actions(&w);
        let mut actions:Vec<_>=legal.iter().filter(|a| !matches!(a,
            Action::DrinkPotion{..}|Action::UsePotion{..}|Action::EndTurn)).collect();
        if actions.is_empty(){
            actions.extend(legal.iter().filter(|a|matches!(a,Action::EndTurn)));
        }
        if actions.is_empty(){break;}
        let mut salt=next(&mut stream);
        for i in (1..actions.len()).rev() {
            let j=next(&mut salt) as usize%(i+1);
            actions.swap(i,j);
        }
        let mut best=i32::MIN;
        for i in 0..width{
            let first=actions[i%actions.len()];
            let (q,next_state)=try51(&w,first,next(&mut stream),cfg,0,0);
            if q>best{best=q;state=next_state;}
        }
        let change=best-cfg[2]*threat56(&w);
        result+=((i64::from(factor)*i64::from(change))/10000) as i32;
        factor=factor*gamma/100;
    }
    result
}

"""


def patch(source):
    s = previous(source)
    anchor = "            let delta: Vec<_> = z.iter().zip(&raw).map(|(a, b)| a - b).collect();"
    s = one(s, anchor, RANK + anchor)
    s = one(s, "fn continue68(", MORE + "fn continue68(")
    s = one(
        s, "let deep=cfg[6]==28 || cfg[6]==29;", "let deep=(28..=34).contains(&cfg[6]);"
    )
    s = one(s, "matches!(cfg[6],28|29)", "(28..=34).contains(&cfg[6])")
    s = one(
        s,
        "map(|s|continue68(s,cfg,seed))",
        "map(|s|if cfg[6]<30{continue68(s,cfg,seed)}else{multi70(s,cfg,seed)})",
    )
    s = one(
        s,
        "(bonus-mid).clamp(-54,54)",
        r"""{
        let cap=if cfg[6]<=31 {54} else {144};
        (bonus-mid).clamp(-cap,cap)
    }""",
    )
    return one(
        s,
        "if cfg[7]==4 && cfg[6]>=60 {",
        r"""
        if cfg[7]==4 && matches!(cfg[6],33|34){
            let peak=*best.iter().max().unwrap();
            // Avoid a catastrophic loss in a single hidden sample vetoing an
            // option favored by both other worlds.
            let limit=if cfg[6]==33 {108}else{54};
            for x in &mut best{*x=(*x-peak).max(-limit);}
        }
        if cfg[7]==4 && cfg[6]>=60 {""",
    )


def build():
    p = WORK / "examples/roll70.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll70",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
