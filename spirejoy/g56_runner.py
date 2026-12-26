"""Blind rollout variants. No training signals or named components in the engine."""

import subprocess

from g39_build import WORK, one
from g54_runner import patch as source

BIN = WORK / "target/release/examples/guard56"


def patch(src):
    s = source(src)
    s = one(
        s,
        "fn try51(",
        r"""
thread_local! {
    static CREDIT56:bool = std::env::var_os("SPIRE_CANCEL56").is_some();
}
fn threat56(w:&sts2_core::CombatState)->i32{
    w.creatures.iter().filter(|c| c.species.is_some() && c.current_hp>0)
      .filter_map(|c|sts2_core::combat_loop::effective_intent_of(w,c))
      .map(|(d,n)| d.clamp(0,10000)*i32::from(n))
      .fold(0,|a,x|(a+x).min(10000))
}
fn try51(""",
    )
    s = one(
        s,
        "    let extra=DISCOUNT54.get();",
        r"""    let extra=DISCOUNT54.get();
    let credit=CREDIT56.with(|&v|v);
    let mut threat=if credit{threat56(root)}else{0};
    let mut last=threat;
    let mut prior_block=0;
""",
    )
    s = one(
        s,
        "        let _=sts2_core::apply(&mut w,action);",
        r"""
        if credit && matches!(action,Action::EndTurn) {last=threat56(&w);}
        let _=sts2_core::apply(&mut w,action);""",
    )
    s = one(
        s,
        "        if done {break if t>0. {1} else {-1};}",
        r"""
        if credit && (done || w.round!=start){
            let cancelled=if done && t>0. {threat}else{(threat-last).max(0)};
            OUT50.with(|out|{
                let mut r=out.get();
                let covered=r.blocks-prior_block;
                // No extra credit for cancelling an attack already fully blocked.
                let bonus=cancelled.min((threat-covered).max(0));
                r.blocks+=bonus;
                prior_block=r.blocks;
                out.set(r);
            });
            if !done && extra>0 && first.is_none(){
                threat=threat56(&w);
                last=threat;
            }
        }
        if done {break if t>0. {1} else {-1};}""",
    )
    return s


if __name__ == "__main__":
    p = WORK / "examples/guard56.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "guard56",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
