"""Build a routed actor with a linear readout for dynamic public option fields."""

import subprocess

from g39_build import WORK, one

BIN = WORK / "target/release/examples/routed44"


def patch(src):
    # Choice adapter is optional. The standard turn, reward menu and route
    # paths retain their original input and sampling order.
    src = one(
        src,
        """        let (z, h) = if row.is_combat {
            self.combat.forward_row(&row).unwrap()""",
        """        let (z, h) = if row.is_combat && d.dtype==dt::COMBAT_CHOICE {
            thread_local! {
                static CHOICE: Option<(E2eNet,Vec<f32>)>=std::env::var_os("SPIRE_CHOICE44").map(|p|{
                    let dir=std::path::PathBuf::from(p);
                    let net=E2eNet::from_bytes(&std::fs::read(dir.join("combat.e2ew")).unwrap()).unwrap();
                    let w:Vec<f32>=serde_json::from_slice(&std::fs::read(dir.join("numeric.json")).unwrap()).unwrap();
                    assert_eq!(w.len(),net.header().layout.n_cont);
                    (net,w)
                });
            }
            CHOICE.with(|source| {
                let Some((net,w))=source else {return self.combat.forward_row(&row).unwrap();};
                let (mut logits,h)=net.forward_row(&row).unwrap();
                for (score,&idx) in logits.iter_mut().zip(&row.cls_tok) {
                    let start=idx as usize*w.len();
                    let v=&row.cont[start..start+w.len()];
                    let mut sum=0f32;
                    let mut norm=0f32;
                    for (&bits,&weight) in v.iter().zip(w){
                        let x=sts2_e2e::net::f16_to_f32(bits);
                        sum+=weight*x;
                        norm+=x*x;
                    }
                    *score+=sum/norm.sqrt().max(1.);
                }
                (logits,h)
            })
        } else if row.is_combat {
            self.combat.forward_row(&row).unwrap()""",
    )
    marker = "                    if probe && row.is_combat {"
    return one(
        src,
        marker,
        """
                    // Emit diagnostics after sampling. No flag is inspected by the sampler.
                    if d.dtype==dt::COMBAT_CHOICE && std::env::var_os("SPIRE_AUDIT44").is_some() {
                        if let Some(i)=path.history.current {
                            let n=path.history.fights.get(&i).unwrap()["events"].as_array().unwrap().len();
                            let hand:Vec<u32>=path.env.rm().combat.as_ref().unwrap().player.hand.iter().map(|x|x.get()).collect();
                            let width=self.combat.header().layout.n_cont;
                            let column=sts2_e2e::schema::sc("SLY");
                            let flags:Vec<u16>=row.cls_tok.iter().map(|&j|row.cont[j as usize*width+column]).collect();
                            eprintln!("{}",json!([i,n,hand,z,c,d.members,flags]));
                        }
                    }
"""
        + marker,
    )


def build():
    out = WORK / "examples/routed44.rs"
    out.write_text(patch(out.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "routed44",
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
