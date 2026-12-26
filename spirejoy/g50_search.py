"""Offline turn proposals. The released and evaluated actors never load this binary."""

import subprocess

from g39_build import WORK, one
from g49_runner import patch as parent

BIN = WORK / "target/release/examples/proposal50"
CODE = r"""
#[derive(Default,Clone,Copy)]
struct Output50 {
    hits:i32, blocks:i32, kills:i32, spent:i32, ended:bool
}
thread_local! {
    static OUT50: std::cell::Cell<Output50> = Default::default();
}
fn count50(_s:&sts2_core::CombatState,event:Observed){
    OUT50.with(|c|{
        let mut r=c.get();
        if !r.ended {
            match event {
                Observed::Begin => r.ended=true,
                Observed::Entry(E::DamageReceived{receiver:L::Monster{..},hp_before,hp_after,..},_)=>{
                    r.hits+=(hp_before-hp_after.max(0)).max(0);
                    r.kills+=(hp_before>0 && hp_after<=0) as i32;
                }
                Observed::Entry(E::DamageReceived{receiver:L::Player(_),blocked,..},_)=>r.blocks+=blocked.max(0),
                _=>{}
            }
        }
        c.set(r);
    });
}

fn finish50(env:&E2eEnv,d:&Decision,first:usize,mut rng:u64,block:i32,price:i32)->(i32,Vec<usize>){
    let start=d.combat.as_ref().unwrap();
    let mut e=env.clone();
    let mut path=vec![];
    let mut a=first;
    let mut kind=d.kinds[d.members[a][0]];
    OUT50.with(|c|c.set(Output50::default()));
    let old=event_log::set_observer(Some(count50));
    let status=loop{
        path.push(a);
        if matches!(kind,4|5){ OUT50.with(|c|{let mut r=c.get();r.spent+=1;c.set(r);}); }
        match e.step(a){
            Step::Terminal(t)=>{
                assert!(matches!(t.outcome,"won"|"lost"|"capped"),"{:?}",t.error);
                break if t.won{1}else{-1};
            },
            Step::Decision(n)=>{
                let Some(v)=n.combat.as_ref() else{break 1;};
                if v.fight!=start.fight{break 1;}
                if v.turn!=start.turn{break 0;}
                if path.len()>=32{break -2;}
                // The first move is exhaustive. Finish the sequence with uniform legal
                // non-potion plays. All choices stay available at the next root.
                let mut pool=Vec::new();
                let mut stop=None;
                for (idx,m) in n.members.iter().enumerate(){
                    match n.kinds[m[0]] {
                        3=>stop=Some(idx),
                        4|5=>{},
                        _=>pool.push(idx)
                    }
                }
                a=if !pool.is_empty(){pool[next(&mut rng) as usize%pool.len()]}
                  else if let Some(t)=stop{t}else{next(&mut rng)as usize%n.members.len()};
                kind=n.kinds[n.members[a][0]];
            }
        }
    };
    event_log::set_observer(old);
    let r=OUT50.with(|c|c.get());
    (status*100000+10*r.hits+block*r.blocks+90*r.kills-price*r.spent,path)
}

fn propose50(env:&E2eEnv,d:&Decision,z:&[f32],rng:&mut u64,cfg:&[i32])->(Vec<usize>,Vec<i32>){
    let mut scores=vec![i32::MIN;z.len()];
    let mut best=vec![];
    let mut value=f64::NEG_INFINITY;
    for _ in 0..cfg[0] {
        let seed=next(rng);
        for a in 0..z.len(){
            let (v,path)=finish50(env,d,a,seed,cfg[1],cfg[2]);
            scores[a]=scores[a].max(v);
            let total=v as f64 + 0.01*(z[a] as f64).clamp(-20.,20.);
            if total>value {
                value=total;
                best=path;
            }
        }
    }
    assert!(!best.is_empty());
    (best,scores)
}
"""


def patch(src):
    src = parent(src)
    src = one(
        src,
        "        let mut picks = vec![];",
        r"""
        let mut picks = vec![];
        let mut rng50=path.rng^0x71059ac1;
        let mut plan50=std::collections::VecDeque::new();
        let mut probes50=vec![];
        let cfg50:Vec<i32>=std::env::var("SPIRE_PROPOSE50").unwrap_or_else(|_|"0,0,0".into()).split(',').map(|v|v.parse().unwrap()).collect();
        assert!(cfg50.len()==3 && cfg50[0]>=0);
        """,
    )
    src = one(
        src,
        '                    if std::env::var_os("SPIRE_ROUTES47").is_some(){',
        r"""
                    let c=if row.is_combat && cfg50[0]>0{
                        if plan50.is_empty(){
                            let (moves,scores)=propose50(&path.env,&d,&z,&mut rng50,&cfg50);
                            probes50.push(json!([writer.count,d.combat.as_ref().unwrap().fight,d.act,moves,scores,c]));
                            plan50.extend(moves);
                        }
                        plan50.pop_front().unwrap()
                    }else{assert!(plan50.is_empty());c};
                    if std::env::var_os("SPIRE_ROUTES47").is_some(){""",
    )
    return (
        one(
            src,
            "            return Ok(result);",
            '            result["probes50"]=json!(probes50); return Ok(result);',
        )
        + CODE
    )


if __name__ == "__main__":
    path = WORK / "examples/proposal50.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "proposal50",
            "--offline",
            "--locked",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
