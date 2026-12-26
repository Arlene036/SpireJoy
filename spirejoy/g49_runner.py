"""Optional public-token attention residual after frozen self-trained scores."""

import subprocess

from g39_build import WORK, one
from g48_runner import patch as prior

BIN = WORK / "target/release/examples/paired49"
EXTRA = r"""
struct Transfer49 {
    build:E2eNet,
    combat:E2eNet,
    link:[[f32;32];10],
    scope:String,
    draft:bool,
    amplitude:f32,
}
impl Transfer49 {
    fn load()->Option<Self> {
        let p=std::path::PathBuf::from(std::env::var_os("SPIRE_PAIR49")?);
        let info:Value=serde_json::from_slice(&std::fs::read(p.join("edges.json")).unwrap()).unwrap();
        let mut link:[[f32;32];10]=serde_json::from_value(info["context39"].clone()).unwrap();
        let scale:f32=std::env::var("SPIRE_LINK49").unwrap().parse().unwrap();
        for x in link.iter_mut().flatten(){*x*=scale;}
        Some(Self{
          build:E2eNet::from_bytes(&std::fs::read(p.join("build.e2ew")).unwrap()).unwrap(),
          combat:E2eNet::from_bytes(&std::fs::read(p.join("combat.e2ew")).unwrap()).unwrap(),
          link,
          scope:std::env::var("SPIRE_WINDOW49").unwrap(),
          draft:std::env::var("SPIRE_DRAFT49").unwrap()=="1",
          amplitude:std::env::var("SPIRE_AMPLITUDE49").unwrap().parse().unwrap(),
        })
    }
    fn apply(&self,z:&mut [f32],d:Vec<f32>){
        assert_eq!(z.len(),d.len());
        for (v,x) in z.iter_mut().zip(d) {*v+=self.amplitude*2.*(x*0.5).tanh();}
    }
}
thread_local!{
    static PAIR49:Option<Transfer49>=Transfer49::load();
    static SEEN49:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};
}

fn fight49(row:&PolicyRow,z:&mut [f32],d:&Decision){
    if d.dtype!=1 || z.len()<2{return;}
    let boss=d.combat.as_ref().unwrap().room=="boss";
    PAIR49.with(|net|{
        let Some(m)=net else{return};
        let apply=match m.scope.as_str(){
            "none"=>false,
            "once"=>d.act==1 && boss && !SEEN49.replace(true),
            "boss"=>d.act==1 && boss,
            "late"=>d.act>1,
            "fromboss"=>d.act>1 || boss,
            "always"=>true,
            _=>unreachable!(),
        };
        if apply{m.apply(z,m.combat.forward_row(row).unwrap().0);}
    });
}

fn pick49(row:&PolicyRow,z:&mut [f32],edge:&[[f32;10]]){
    if z.len()<2{return;}
    PAIR49.with(|net|{
        let Some(m)=net else{return;};
        if m.draft{m.apply(z,m.build.graph39(row,edge,&m.link).unwrap().0);}
    });
}
"""


def patch(src):
    src = prior(src)
    src = one(
        src, "        (row,z,h)", "        fight49(&row,&mut z,d);\n        (row,z,h)"
    )
    src = one(
        src,
        "super::split47(_row,&raw,&x,z);",
        "super::split47(_row,&raw,&x,z);\n            super::pick49(_row,z,&x);",
    )
    return src + EXTRA


if __name__ == "__main__":
    p = WORK / "examples/paired49.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "paired49",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
