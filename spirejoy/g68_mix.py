"""Extend the best first-turn rollout in each sampled world. No card lookups."""

import subprocess

from g39_build import WORK, one
from g64_mix import patch as previous

BIN = WORK / "target/release/examples/look68"

# Each suffix starts at a turn boundary in the sampled world. Do not
# re-randomize private state using the real draw order. Pair fresh streams
# across candidates and keep the next world's seed independent of play length.
EXTRA = r"""
fn continue68(mut state:Option<sts2_core::CombatState>,cfg:&[i32],seed:u64)->i32{
    use sts2_core::Action;
    let mut result=0;
    let gamma=DISCOUNT54.get();
    let mut factor=gamma*100;
    let mut stream=seed;
    for _ in 0..2{
        let Some(w)=state.take() else {break;};
        let mut rng=next(&mut stream);
        let mut end=None;
        let mut pick=None;
        let mut n=0;
        for a in sts2_core::legal_actions(&w) {
            match a {
                Action::DrinkPotion{..}|Action::UsePotion{..}=>{},
                Action::EndTurn=>end=Some(a),
                _=>{n+=1;if next(&mut rng)%n==0{pick=Some(a);}}
            }
        }
        let Some(first)=pick.or(end) else{break;};
        let (score,after)=try51(&w,&first,rng,cfg,0,0);
        // Count only incremental threat not neutralized in this suffix turn.
        let change=score-cfg[2]*threat56(&w);
        result+=((i64::from(factor)*i64::from(change))/10000) as i32;
        state=after;
        factor=factor*gamma/100;
    }
    result
}
"""


def patch(src):
    s = previous(src)
    s = one(
        s,
        "slot:u64,salt:u64)->i32{",
        "slot:u64,salt:u64)->(i32,Option<sts2_core::CombatState>){",
    )
    s = one(
        s,
        "let extra=DISCOUNT54.get();",
        "let deep=cfg[6]==28 || cfg[6]==29; let extra=if deep {0} else {DISCOUNT54.get()};",
    )
    s = one(
        s,
        "match first{Some(q)=>q+(value-q-debit)*extra/100, None=>value}",
        r"""
    let score=match first{Some(q)=>q+(value-q-debit)*extra/100, None=>value};
    (score,if deep && end==0{Some(w)}else{None})""",
    )
    s = one(s, "fn table51(", EXTRA + "\nfn table51(")
    s = one(
        s,
        "let mut best=vec![i32::MIN;actions.len()];",
        r"""
        let mut best=vec![i32::MIN;actions.len()];
        let mut after=vec![None;actions.len()];""",
    )
    s = one(
        s,
        "for (a,q) in actions.iter().zip(&mut best){\n                *q=(*q).max(try51(&w,a,seed,cfg,slot as u64,salt));",
        r"""
            for ((a,q),dst) in actions.iter().zip(&mut best).zip(&mut after){
                let (score,result)=try51(&w,a,seed,cfg,slot as u64,salt);
                if score>*q{
                    *q=score;
                    *dst=result;
                }""",
    )
    return one(
        s,
        "if cfg[7]==4 && cfg[6]>=60 {",
        r"""
        if cfg[7]==4 && matches!(cfg[6],28|29){
            // Consume the two slots used by the short control before the next world.
            next(&mut rng); next(&mut rng);
            let seed=salt^0xefbea3aff132259d;
            let gain:Vec<i32>=after.into_iter().map(|s|continue68(s,cfg,seed)).collect();
            // Mode 29 limits leverage from one unusually lucky or bad suffix.
            let mut sorted=gain.clone();
            sorted.sort_unstable();
            let mid=sorted[sorted.len()/2];
            for (v,bonus) in best.iter_mut().zip(gain){
                *v+=if cfg[6]==28{bonus}else{(bonus-mid).clamp(-54,54)};
            }
        }
        if cfg[7]==4 && cfg[6]>=60 {""",
    )


if __name__ == "__main__":
    p = WORK / "examples/look68.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "look68",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
