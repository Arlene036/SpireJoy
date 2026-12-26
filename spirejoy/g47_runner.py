"""CPU inference for conditional draft policies. All base parameters remain self-trained."""

import subprocess

from g39_build import WORK, one
from g45_runner import EXT
from g45_runner import patch as prior

BIN = WORK / "target/release/examples/routed47"

EXTRA = r"""
thread_local! {
    static RANK47: Option<Residual45> = Residual45::load("SPIRE_RANK47",true);
    static GATE47: Option<Residual45> = Residual45::load("SPIRE_GATE47",true);
    static BOSS47: Option<Residual45> = Residual45::load("SPIRE_BOSS47",false);
}
fn logsum47(x:&[f32], cards:&[usize])->f32 {
    let m=cards.iter().map(|&i|x[i]).fold(f32::NEG_INFINITY,f32::max);
    m+cards.iter().map(|&i|(x[i]-m).exp()).sum::<f32>().ln()
}
fn split47(row:&PolicyRow,raw:&[f32],edges:&[[f32;10]],z:&mut [f32]){
    let Some(policy)=std::env::var_os("SPIRE_SPLIT47") else{return;};
    let cards:Vec<_>=(0..z.len()).filter(|&i|row.cls_kind[i]==17).collect();
    let skip:Vec<_>=(0..z.len()).filter(|&i|row.cls_kind[i]==18).collect();
    if cards.is_empty() || skip.len()>1 || row.cls_kind.iter().any(|&k|!matches!(k,17|18|19)){return;}
    let mut group=cards.clone();
    group.extend_from_slice(&skip);
    let total=logsum47(z,&group);
    let mut free=raw.to_vec();
    rank47(row,raw,edges,&mut free);
    let mut condition=free.clone();
    let gain=std::env::var("SPIRE_GAIN47").unwrap().parse::<f32>().unwrap();
    assert!(gain.is_finite());
    for &i in &cards {condition[i]+=gain*(1.2*edges[i][0]+0.8*edges[i][4]);}
    if policy=="gate" {condition.clone_from_slice(z);}
    if let Some(&j)=skip.first(){
        let odds=if policy=="rank" {
            logsum47(z,&cards)-z[j]
        }else{
            let mut t=vec![0.;z.len()];
            gate47(row,raw,edges,&mut t);
            let norm=logsum47(&free,&cards);
            cards.iter().map(|&i|(free[i]-norm).exp()*t[i]).sum::<f32>()
        };
        let norm=logsum47(&condition,&cards);
        z[j]=0.;
        for &i in &cards {z[i]=condition[i]-norm+odds;}
    }else{for &i in &cards {z[i]=condition[i];}}
    if group.len()<z.len(){
        let delta=total-logsum47(z,&group);
        for &i in &group {z[i]+=delta;}
    }
    assert!(z.iter().all(|v|v.is_finite()));
}
"""


def patch(src):
    src = prior(src)
    src = one(
        src,
        "        if d.dtype==1 {turn45(&row,&mut z);}",
        """
        if d.dtype==1 {
            turn45(&row,&mut z);
            if d.combat.as_ref().is_some_and(|v|v.room=="boss"){
                if std::env::var_os("SPIRE_TAG47").is_some(){eprintln!("boss");}
                boss47(&row,&mut z);
            }
        }
        if row.is_combat {
            if let Ok(v)=std::env::var("SPIRE_TEMP47"){
                let t=v.parse::<f32>().unwrap();
                assert!(t>0. && t.is_finite());
                for x in &mut z {*x/=t;}
            }
        }""",
    )
    src = one(
        src,
        "            super::draft45(_row,&raw,&x,z);",
        """            super::draft45(_row,&raw,&x,z);
            super::split47(_row,&raw,&x,z);""",
    )
    turn, draft = EXT[EXT.index("fn turn45(") :].split("fn draft45(")
    src += EXTRA + turn.replace("turn45", "boss47").replace("TURN45", "BOSS47")
    for module in ("rank47", "gate47"):
        src += "fn " + module + "(" + draft.replace("DRAFT45", module.upper())
    mark = "                    // Emit diagnostics after sampling."
    src = one(
        src,
        mark,
        """
                    if std::env::var_os("SPIRE_ROUTES47").is_some(){
                        let boss=d.combat.as_ref().is_some_and(|v|v.room=="boss");
                        eprintln!("{}",json!([writer.count,d.dtype,boss,c]));
                    }
"""
        + mark,
    )
    return src


if __name__ == "__main__":
    path = WORK / "examples/routed47.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "routed47",
            "--release",
            "--offline",
            "--locked",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )
