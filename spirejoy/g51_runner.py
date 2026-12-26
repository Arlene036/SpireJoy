"""Blindfold only the hypothetical combat state. Never play a sampled suffix."""

import subprocess

from g39_build import WORK, one
from g49_runner import patch as parent
from g50_search import CODE as observer

BIN = WORK / "target/release/examples/public51"
CODE = (
    one(
        observer[: observer.index("fn finish50")],
        "r.hits+=(hp_before-hp_after.max(0)).max(0);",
        r"""
                    let drop=(i64::from(hp_before)-i64::from(hp_after.max(0))).max(0);
                    if drop>10000 {
                        if std::env::var_os("SPIRE_AUDIT51").is_some(){eprintln!("excluded {} -> {}",hp_before,hp_after);}
                    }else{
                        r.hits=r.hits.saturating_add(drop as i32).min(10000);
                    }
                    """,
    )
    .replace(
        "r.kills+=(hp_before>0 && hp_after<=0)",
        "r.kills+=(drop<=10000 && hp_before>0 && hp_after<=0)",
    )
    .replace(
        "r.blocks+=blocked.max(0)",
        "r.blocks=r.blocks.saturating_add(blocked.clamp(0,10000)).min(10000)",
    )
    + r"""
fn try51(root:&sts2_core::CombatState,a:&sts2_core::Action,mut rng:u64,cfg:&[i32])->i32{
    use sts2_core::Action;
    let mut w=root.clone();
    let start=w.round;
    let mut action=a.clone();
    let mut count=0;
    OUT50.with(|c|c.set(Output50::default()));
    let prior=event_log::set_observer(Some(count50));
    let end=loop{
        count+=1;
        if matches!(action,Action::DrinkPotion{..}|Action::UsePotion{..}){
            OUT50.with(|c|{let mut r=c.get();r.spent+=1;c.set(r)});
        }
        let _=sts2_core::apply(&mut w,action);
        let (done,t)=sts2_core::terminal_value(&w);
        if done {break if t>0. {1} else {-1};}
        if w.round!=start{break 0;}
        if count>=32{break -2;}
        let legal=sts2_core::legal_actions(&w);
        let mut end=None;
        let mut pick=None;
        let mut n=0;
        for act in legal{
            match act{
                Action::DrinkPotion{..}|Action::UsePotion{..}=>{},
                Action::EndTurn=>end=Some(act),
                _=>{n+=1;if next(&mut rng)%n==0{pick=Some(act);}}
            }
        }
        let Some(v)=pick.or(end) else{break -2;};
        action=v;
    };
    event_log::set_observer(prior);
    let r=OUT50.with(|c|c.get());
    10*r.hits+cfg[2]*r.blocks+cfg[3]*r.kills-cfg[4]*r.spent+
        match end{1=>cfg[5],0=>0,-1=>-1100,_=>-2500}
}

fn table51(root:&sts2_core::CombatState,d:&Decision,mut rng:u64,cfg:&[i32])->Vec<Vec<i32>>{
    let actions:Vec<_>=d.members.iter().map(|m|bridge_action(&d.actions[m[0]]).unwrap()).collect();
    let mut values=vec![];
    for _ in 0..cfg[0]{
        let mut w=root.clone();
        sts2_core::blindfold::blindfold_root(&mut w,next(&mut rng));
        let mut best=vec![i32::MIN;actions.len()];
        for _ in 0..cfg[1]{
            let seed=next(&mut rng);
            for (a,q) in actions.iter().zip(&mut best){
                *q=(*q).max(try51(&w,a,seed,cfg));
            }
        }
        values.push(best);
    }
    values
}
fn probe51(env:&E2eEnv,d:&Decision,z:&[f32],idx:usize,cfg:&[i32],verify:bool)->(usize,Vec<Vec<i32>>){
    let cs=env.rm().combat.as_ref().unwrap();
    let seed=0x19e06b048e5ead7u64.wrapping_add(idx as u64);
    let scores=table51(cs,d,seed,cfg);
    if verify{
        let mut alt=cs.clone();
        sts2_core::blindfold::blindfold_root(&mut alt,seed^0x534aa710);
        assert_eq!(scores,table51(&alt,d,seed,cfg));
    }
    let maximum=z.iter().copied().fold(f32::NEG_INFINITY,f32::max);
    let mut best=(f64::NEG_INFINITY,0);
    for i in 0..z.len(){
        let q=scores.iter().map(|r|r[i] as f64).sum::<f64>()/scores.len() as f64;
        let t=q+cfg[6] as f64*((z[i]-maximum)as f64).clamp(-8.,0.)+0.001*((z[i]-maximum)as f64).clamp(-100.,0.);
        if t>best.0{best=(t,i);}
    }
    (best.1,scores)
}
"""
)


def patch(src):
    src = parent(src)
    src = one(
        src,
        "        let mut picks = vec![];",
        r"""
        let mut picks = vec![];
        let mut probes51=vec![];
        let cfg51:Vec<i32>=std::env::var("SPIRE_BLIND51").unwrap_or_else(|_|"0,1,18,90,125,250,1,1".into()).split(',').map(|v|v.parse().unwrap()).collect();
        let check51=std::env::var_os("SPIRE_CHECK51").is_some();
        assert!(cfg51.len()==8 && cfg51[0]>=0 && cfg51[1]>0);
        """,
    )
    src = one(
        src,
        '                    if std::env::var_os("SPIRE_ROUTES47").is_some(){',
        r"""
                    let c=if row.is_combat && z.len()>1 && cfg51[0]>0 {
                        let v=d.combat.as_ref().unwrap();
                        let (i,s)=probe51(&path.env,&d,&z,writer.count,&cfg51,check51);
                        let use_it=match cfg51[7]{
                            0=>false,1=>true,2=>d.dtype==1,3=>d.dtype!=1,_=>unreachable!(),
                        };
                        probes51.push(json!([writer.count,v.fight,v.turn,d.dtype,d.act,s,c,i]));
                        if use_it{i}else{c}
                    }else{c};
                    if std::env::var_os("SPIRE_ROUTES47").is_some(){""",
    )
    return (
        one(
            src,
            "            return Ok(result);",
            '            result["probes51"]=json!(probes51); return Ok(result);',
        )
        + CODE
    )


if __name__ == "__main__":
    p = WORK / "examples/public51.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "public51",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
