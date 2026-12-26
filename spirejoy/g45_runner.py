"""Build a CPU runner. Route only public option features through the learned addenda."""

import subprocess

from g39_build import WORK, one
from g44_runner import patch as router

BIN = WORK / "target/release/examples/routed45"

EXT = r"""
struct Residual45 {
    w: Vec<Vec<f32>>, b: Vec<f32>, out: Vec<f32>, graph: bool,
    content: BTreeMap<String,Vec<f32>>,
}
impl Residual45 {
    fn load(var:&str,draft:bool)->Option<Self>{
        let file=std::env::var_os(var)?;
        let mut a:Value=serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
        let content=if draft {
            serde_json::from_slice(&std::fs::read(std::env::var_os("SPIRE_STATIC45").unwrap()).unwrap()).unwrap()
        }else{BTreeMap::new()};
        Some(Self{w:serde_json::from_value(a["w"].take()).unwrap(),b:serde_json::from_value(a["b"].take()).unwrap(),out:serde_json::from_value(a["out"].take()).unwrap(),graph:a["graph"].as_bool().unwrap(),content})
    }
    fn score(&self,x:&[f32])->f32{
        let mut v=0.;
        for ((w,b),o) in self.w.iter().zip(&self.b).zip(&self.out){
            assert_eq!(w.len(),x.len());
            let s=w.iter().zip(x).fold(*b,|sum,(w,x)|sum+w*x.clamp(-6.,6.));
            v+=o*s/(1.+(-s).exp());
        }
        assert!(v.is_finite());
        v
    }
}
thread_local! {
    static TURN45: Option<Residual45> = Residual45::load("SPIRE_TURN45",false);
    static DRAFT45: Option<Residual45> = Residual45::load("SPIRE_DRAFT45",true);
}
fn f45(r:&PolicyRow,i:usize,j:usize)->f32{
    sts2_e2e::net::f16_to_f32(r.cont[i*210+j])
}
fn turn45(row:&PolicyRow,z:&mut [f32]){
    TURN45.with(|opt|{
        let Some(m)=opt else{return};
        let state=row.sec.iter().enumerate().position(|(i,&s)|s==0&&row.tok_flags[i]&4==0).unwrap();
        let peak=z.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        let incoming=f45(row,state,39)*50.;
        for (idx,v) in z.iter_mut().enumerate(){
            let i=row.cls_tok[idx] as usize;
            assert_eq!(row.tok_flags[i]&4,0);
            let mut x=Vec::with_capacity(34);
            x.push((*v-peak)/12.);
            for col in [18,21,22,25,27,28,32,33,34,38,39]{x.push(f45(row,state,col));}
            for kind in 1..=5{x.push((row.cls_kind[idx]==kind) as u8 as f32);}
            for col in [0,1,2,3,9,10,16,17,62,63,64]{x.push(f45(row,i,col));}
            let target=f45(row,i,63)*100.;
            let dmg=f45(row,i,if target>0.{64}else{16})*30.;
            let blk=f45(row,i,17)*20.;
            let usable=blk.min(incoming);
            x.push(if target>0.{dmg.min(target)}else{dmg}/10.);
            x.push((target>0.&&dmg+0.05>=target) as u8 as f32);
            x.push(usable/5.);
            x.push((blk-usable)/5.);
            x.push((incoming-usable)/20.);
            x.push((blk>0.&&incoming>0.) as u8 as f32);
            *v+=m.score(&x);
        }
    });
}
fn draft45(row:&PolicyRow,raw:&[f32],edges:&[[f32;10]],z:&mut [f32]){
    DRAFT45.with(|opt|{
        let Some(m)=opt else{return};
        assert_eq!(row.sec[0],22);
        assert_eq!(row.tok_flags[0]&4,0);
        let peak=raw.iter().copied().fold(f32::NEG_INFINITY,f32::max);
        for (idx,v) in z.iter_mut().enumerate(){
            let i=row.cls_tok[idx] as usize;
            assert_eq!(row.tok_flags[i]&4,0);
            let id=row.cat[32*i+17];
            let mut x=Vec::with_capacity(65);
            x.push((raw[idx]-peak)/12.);
            x.push((row.cls_kind[idx]==18) as u8 as f32);
            for col in [122,123,124,129,130]{x.push(f45(row,0,col));}
            if let Some(vec)=m.content.get(&id.to_string()){x.extend_from_slice(vec)}else{x.extend([0.;48])}
            x.extend(if m.graph {edges[idx]}else{[0.;10]});
            *v+=m.score(&x);
        }
    });
}
"""


def patch(src):
    src = router(src)
    src = one(
        src,
        "        (row, z, h)",
        """        let mut z=z;
        if d.dtype==1 {turn45(&row,&mut z);}
        (row,z,h)""",
    )
    src = one(
        src,
        "            let delta: Vec<_> = z.iter()",
        """            if std::env::var_os("SPIRE_ZERO45").is_some() {
                x.fill([0.;10]);
                z.clone_from(&raw);
            }
            super::draft45(_row,&raw,&x,z);
            let delta: Vec<_> = z.iter()""",
    )
    src = one(
        src,
        "let mut budget = if natural { [12usize, 20usize] } else { [4; 2] };",
        "let mut budget=remain;",
    )
    return src + EXT


def build():
    example = WORK / "examples/routed45.rs"
    example.write_text(patch(example.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "routed45",
            "--release",
            "--locked",
            "--offline",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
