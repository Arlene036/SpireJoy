"""Alternative search for the scratch simulator. Score several first turns before pruning."""

import subprocess

from g39_build import WORK, one
from g101_runner import patch as inherited

BIN = WORK / "target/release/examples/roll107"

DELAYED = """
fn delayed107(w:&sts2_core::CombatState, actions:&[sts2_core::Action], cfg:&[i32], rng:&mut u64, mode:i32)->Vec<i32>{
    // Fix the same first-turn samples and world seeds as mode 35.
    let salt=*rng;
    let seeds:Vec<_>=(0..cfg[1]).map(|_|next(rng)).collect();
    next(rng);next(rng);
    let depth=match mode {45=>0,46=>1,47=>3,48|49=>6,_=>unreachable!()};
    let mut legacy=cfg.to_vec();
    legacy[6]=35;
    let mut best=vec![i32::MIN;actions.len()];
    for (j,a) in actions.iter().enumerate(){
        for (slot,s) in seeds.iter().enumerate(){
            let (mut v,mut state)=try51(w,a,*s,&legacy,slot as u64,salt);
            // Same continuation randomness for all sibling choices and slots.
            let mut stream=salt^0xefbea3aff132259d;
            let mut factor=10000i64;
            for _ in 0..depth {
                let Some(st)=state.take() else {break;};
                let (delta,after)=backup101(&st,&legacy,&mut stream,if mode==49 {2}else{1});
                factor=factor*i64::from(DISCOUNT54.get())/100;
                v+=((i64::from(delta)*factor)/10000) as i32;
                state=after;
            }
            best[j]=best[j].max(v);
        }
    }
    let peak=*best.iter().max().unwrap();
    for x in &mut best { *x=(*x-peak).max(-108); }
    best
}
"""


def patch(s):
    s = inherited(s)
    s = one(s, "fn table51(", DELAYED + "\nfn table51(")
    return one(
        s,
        "let mut best=vec![i32::MIN;actions.len()];\n        let mut after=",
        """if (45..=49).contains(&cfg[6]){
            values.push(delayed107(&w,&actions,cfg,&mut rng,cfg[6]));
            continue;
        }
        let mut best=vec![i32::MIN;actions.len()];
        let mut after=""",
    )


if __name__ == "__main__":
    path = WORK / "examples/roll107.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll107",
            "--locked",
            "--offline",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )
