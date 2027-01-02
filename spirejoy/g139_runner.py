"""Fixed-width turn search for a scratch policy. Only touches the research runner."""

import subprocess

from g39_build import WORK, one
from g138_runner import patch as previous

BIN = WORK / "target/release/examples/roll139"


def patch(source):
    s = previous(source)
    s = one(
        s, "if (41..=44).contains(&probe92[6])", "if (41..=45).contains(&probe92[6])"
    )
    s = one(
        s,
        "let progressive=matches!(cfg.get(8),Some(42..=44));",
        """let late=cfg.get(8)==Some(&45);
    if late { assert_eq!((cfg[0],cfg[1],cfg[6],cfg[7]),(3,4,35,4)); }
    let progressive=late || matches!(cfg.get(8),Some(42..=44));""",
    )
    s = one(
        s,
        "let (v,delta)=contest101(set,cfg,seed);",
        """let (v,delta)=if late{late139(set,cfg,seed)}else{contest101(set,cfg,seed)};""",
    )
    return (
        s
        + """
// Budget per possible world per root action, excluding early stops.
// Four current lines plus 4 x (1+1) trials to rerank, then 2+2 on the leader.
// The prior uses four current lines plus 3+3+3+3 on one leader.
fn late139(candidates:Vec<(i32,Option<sts2_core::CombatState>)>,cfg:&[i32],seed:u64) -> (i32,i32) {
    let gamma=i64::from(DISCOUNT54.get());
    let mut best=i32::MIN;
    let mut leader=(0,0,None,seed);
    for (q,mut state) in candidates {
        let mut stream=seed;
        let mut gain=0;
        for factor in [gamma*100,gamma*gamma] {
            let Some(w)=state.take() else {break;};
            let (delta,next)=backup101(&w,cfg,&mut stream,1);
            gain+=((factor*i64::from(delta))/10000) as i32;
            state=next;
        }
        let value=q+gain.clamp(-144,144);
        if value>best {
            leader=(q,gain,state,stream);
            best=value;
        }
    }
    let (q,mut gain,mut state,mut stream)=leader;
    let mut factor=gamma*gamma;
    for _ in 0..2 {
        let Some(w)=state.take() else {break;};
        let (delta,next)=backup101(&w,cfg,&mut stream,2);
        factor=factor*gamma/100;
        gain+=((factor*i64::from(delta))/10000) as i32;
        state=next;
    }
    (q,gain)
}
"""
    )


if __name__ == "__main__":
    dst = WORK / "examples/roll139.rs"
    dst.write_text(patch(dst.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll139",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
