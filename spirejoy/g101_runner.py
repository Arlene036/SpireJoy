"""Budgeted combat continuations. Isolated generator for the scratch simulator."""

import subprocess

from g39_build import WORK, one
from g98_runner import patch as original

BIN = WORK / "target/release/examples/roll101"


def patch(s):
    s = original(s)
    # 41 stratification, 42 one-turn backups, 43 progressive backups,
    # 44 progressive without stratification. Keep the old mode available.
    s = one(
        s,
        "if split92 {probe92[6]=35;}",
        """if split92 {probe92[6]=35;}
    // A public room-dependent opportunity cost in the search only.
    if probe92[4]==1001 {
        probe92[4]=match v.room {"boss"=>0,"elite"=>90,_=>260};
    }
    if (41..=44).contains(&probe92[6]) {
        probe92.push(probe92[6]);probe92[6]=35;
    }""",
    )
    s = one(
        s,
        "first.is_none() && matches!(cfg[6],11|12)",
        """first.is_none() && (matches!(cfg[6],11|12) ||
        matches!(cfg.get(8),Some(41..=43)))""",
    )
    # Extract the same one-step rollout for both schedulers.
    a = s.index(
        "        let legal=sts2_core::legal_actions(&w);", s.index("fn multi70(")
    )
    b = s.index("        result+=", a)
    body = (
        s[a:b]
        .replace(
            "if actions.is_empty(){break;}", "if actions.is_empty(){return (0,None);}"
        )
        .replace("&mut stream", "stream")
        .replace("let mut best=i32::MIN;", "let mut state=None; let mut best=i32::MIN;")
    )
    s = (
        s[:a]
        + """        let (change,next_state)=backup101(&w,cfg,&mut stream,width);
        state=next_state;
"""
        + s[b:]
    )
    s = one(
        s,
        "fn multi70(",
        """fn backup101(w:&sts2_core::CombatState,cfg:&[i32],stream:&mut u64,width:usize)->(i32,Option<sts2_core::CombatState>){
    use sts2_core::Action;
"""
        + body
        + """
    (change,state)
}

fn contest101(candidates:Vec<(i32,Option<sts2_core::CombatState>)>,cfg:&[i32],seed:u64) -> (i32,i32) {
    let gamma=DISCOUNT54.get();
    let short=cfg[8]==42;
    let width=if short {3}else{2};
    let mut best=i32::MIN;
    let mut leader=(0,0,None,seed);
    for (q,s) in candidates {
        // Common random numbers across all first turns and root actions.
        let mut stream=seed;
        let (delta,after)=match s {
            Some(w)=>backup101(&w,cfg,&mut stream,width), None=>(0,None)
        };
        let gain=delta*gamma/100;
        let value=q+gain.clamp(-144,144);
        if value>best {
            leader=(q,gain,after,stream);
            best=value;
        }
    }
    let (q,mut gain,mut state,mut stream)=leader;
    if !short {
        let mut factor=gamma*100;
        for _ in 0..2 {
            let Some(w)=state.take() else {break;};
            let (delta,after)=backup101(&w,cfg,&mut stream,2);
            factor=factor*gamma/100;
            gain+=((i64::from(factor)*i64::from(delta))/10000) as i32;
            state=after;
        }
    }
    (q,gain)
}

fn multi70(""",
    )
    s = one(
        s,
        "fn multi70(mut state:Option<sts2_core::CombatState>,cfg:&[i32],seed:u64)->i32{\n    use sts2_core::Action;",
        "fn multi70(mut state:Option<sts2_core::CombatState>,cfg:&[i32],seed:u64)->i32{",
    )
    s = one(
        s,
        "let mut alternatives=Vec::new();",
        """let mut alternatives=Vec::new();
    let progressive=matches!(cfg.get(8),Some(42..=44));
    let mut bank=vec![Vec::new();actions.len()];""",
    )
    s = one(
        s,
        "if score>*q{",
        """if progressive {bank[j].push((score,result));continue;}
                if score>*q{""",
    )
    return one(
        s,
        "let gain:Vec<i32>=after.into_iter().map(|s|if cfg[6]<30{continue68(s,cfg,seed)}else{multi70(s,cfg,seed)}).collect();",
        """let gain:Vec<i32>=if progressive {
        assert_eq!((cfg[0],cfg[1]),(3,4));
        bank.into_iter().zip(&mut best).map(|(set,q)| {
            let (v,delta)=contest101(set,cfg,seed);
            *q=v;delta
        }).collect()
    } else {
        after.into_iter().map(|s|if cfg[6]<30{continue68(s,cfg,seed)}else{multi70(s,cfg,seed)}).collect()
    };""",
    )


if __name__ == "__main__":
    path = WORK / "examples/roll101.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll101",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
