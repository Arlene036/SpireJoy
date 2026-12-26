"""Deploy the horizon and acceptance scores using only the policy's public token rows."""

import subprocess

from g39_build import WORK, one
from g45_runner import EXT
from g47_runner import patch as parent

BIN = WORK / "target/release/examples/routed48"

EXTRA = r"""
thread_local! {
    static HORIZON48: Option<Residual45> = Residual45::load("SPIRE_HORIZON48",false);
    static BUILD48: Option<Residual45> = Residual45::load("SPIRE_BUILD48",false);
    static ACCEPT48: Option<Residual45> = Residual45::load("SPIRE_ACCEPT48",false);
}
fn route48(row:&PolicyRow,z:&mut [f32],camp:bool){
    if z.len()<2 {return;}
    BUILD48.with(|opt|{
        let Some(m)=opt else{return;};
        let peak=z.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        assert_eq!(row.sec[0],22);
        assert_eq!(row.tok_flags[0]&4,0);
        for (a,&j) in row.cls_tok.iter().enumerate(){
            let i=j as usize;
            assert_eq!(row.tok_flags[i]&4,0);
            let mut x=vec![(z[a]-peak)/12.];
            for v in 122..136 {x.push(f45(row,0,v));}
            for v in 146..154 {x.push(f45(row,i,v));}
            for id in 0..11 {x.push((row.cat[i*32+21]==id) as u8 as f32);}
            for id in 1574..1583 {x.push((camp && row.cat[i*32+17]==id) as u8 as f32);}
            assert_eq!(x.len(),m.w[0].len());
            z[a]+=m.score(&x);
        }
    });
}
fn accept48(row:&PolicyRow,condition:&[f32],cards:&[usize],edges:&[[f32;10]])->f32{
    ACCEPT48.with(|opt|{
        let Some(m)=opt else{return 0.;};
        let norm=logsum47(condition,cards);
        let peak=cards.iter().map(|&i|condition[i]).fold(f32::NEG_INFINITY,f32::max);
        let mut x=vec![];
        for v in 122..136{x.push(f45(row,0,v));}
        x.push(cards.iter().map(|&i|peak-condition[i]).sum::<f32>()/(8.*cards.len() as f32));
        x.push((peak-norm).exp());
        x.push(cards.iter().map(|&i|(2.*(condition[i]-norm)).exp()).sum::<f32>());
        x.push(cards.len() as f32/4.);
        for j in 0..10{x.push(cards.iter().map(|&i|(condition[i]-norm).exp()*edges[i][j]).sum::<f32>());}
        for j in 0..10{x.push(cards.iter().map(|&i|edges[i][j]).fold(f32::NEG_INFINITY,f32::max));}
        assert_eq!(x.len(),m.w[0].len());
        m.score(&x).clamp(-4.,4.)
    })
}
"""


def patch(source):
    text = parent(source)
    turn = (
        EXT[EXT.index("fn turn45(") : EXT.index("fn draft45(")]
        .replace("turn45", "horizon48")
        .replace("TURN45", "HORIZON48")
    )
    turn = one(
        turn,
        "    HORIZON48.with",
        """    if z.len()<2 {return;}
    HORIZON48.with""",
    )
    turn = one(
        turn,
        "        for (idx,v)",
        """        let mut all=vec![];
        for (idx,v)""",
    )
    turn = one(
        turn,
        "            *v+=m.score(&x);",
        """            for v in &mut x {*v=v.clamp(-6.,6.);}
            all.push(x);
        }
        for (a,x) in all.iter().enumerate(){
            let mut y=x.clone();
            let cols=[17,28,29,30,31,32,33];
            for j in cols{
                y.push(all.iter().enumerate().filter(|(i,_)| *i!=a).map(|(_,x)|x[j]).fold(f32::NEG_INFINITY,f32::max));
            }
            for j in cols{y.push(all.iter().map(|x|x[j]).sum::<f32>()/all.len() as f32);}
            assert_eq!(y.len(),m.w[0].len());
            z[a]+=m.score(&y);""",
    )
    text = one(
        text,
        '        if row.is_combat {\n            if let Ok(v)=std::env::var("SPIRE_TEMP47")',
        """        if d.dtype==1{horizon48(&row,&mut z);}
        if d.dtype==9 || d.dtype==15 {route48(&row,&mut z,d.dtype==15);}
        if row.is_combat {
            if let Ok(v)=std::env::var("SPIRE_TEMP47")""",
    )
    text = one(
        text,
        "logsum47(z,&cards)-z[j]",
        "logsum47(z,&cards)-z[j]+accept48(row,&condition,&cards,edges)",
    )
    text = one(
        text,
        "                    // Emit diagnostics after sampling.",
        """
                    if std::env::var_os("SPIRE_COUNTS48").is_some() && z.len()>1 && matches!(d.dtype,1|9|15){
                        let k=&row.cls_kind;
                        let pot=k.iter().any(|&v|v==4 || v==5);
                        let state=row.sec.iter().enumerate().position(|(i,&s)|s==0&&row.tok_flags[i]&4==0);
                        let attack=row.cls_tok.iter().any(|&j|f45(&row,j as usize,16)>0.);
                        let shield=row.cls_tok.iter().any(|&j|f45(&row,j as usize,17)>0.);
                        let exposed=state.is_some_and(|s| f45(&row,s,39)>0.);
                        let a=row.cls_tok[c] as usize;
                        eprintln!("{}",json!({"route":d.dtype,"class":k[c],"act":d.act,
                            "room":d.combat.as_ref().map(|v|v.room),"map":row.cat[32*a+21],
                            "potion":pot,"mixed":attack&&shield&&exposed,"block":f45(&row,a,17)>0.,
                            "camp":if d.dtype==15 {row.cat[32*a+17]} else {0}}));
                    }
                    // Emit diagnostics after sampling.""",
    )
    return text + EXTRA + turn


if __name__ == "__main__":
    p = WORK / "examples/routed48.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "routed48",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
