"""Score the multiplier before conditional normalization in the local research runner."""

import subprocess

from g39_build import WORK, one
from g140_runner import patch as previous

BIN = WORK / "target/release/examples/roll142"


def patch(source):
    s = one(
        previous(source),
        "let prompts140=cfg51[6]==46;",
        """let ablation142=cfg51[6];
        let prompts140=matches!(ablation142,46|47|48);""",
    )
    s = one(
        s,
        "let scale=if prompts140 && d.dtype==dt::COMBAT_CHOICE {0.25} else {1.};",
        """let scale=if prompts140 && d.dtype==dt::COMBAT_CHOICE {
          if ablation142==47 {0.} else {0.25}
        } else if ablation142==48 {0.5} else {1.};""",
    )
    return one(
        s,
        """for i in valid {
                z[i] += x[i].iter().zip(w).map(|(v, a)| v * a).sum::<f32>();
            }""",
        """let mut gains=vec![1f32;offers.len()];
            let bias:Vec<f32>=x.iter().map(|row|row.iter().zip(w).map(|(v,a)|v*a).sum()).collect();
            if !self.model["gate142"].is_null() {
                let p:[f32;13]=serde_json::from_value(self.model["gate142"].clone()).unwrap();
                assert!(p.iter().all(|v|v.is_finite()));
                let cards=|| offers.iter().enumerate().filter(|(_,t)| t.0==17).map(|(i,_)|i);
                let peak=cards().map(|i|raw[i]).fold(f32::NEG_INFINITY,f32::max);
                let best=cards().map(|i|bias[i]).fold(0.,f32::max);
                for i in cards() {
                    let v=x[i].iter().zip(p).map(|(v,a)|v*a).sum::<f32>()
                        +p[10]*(raw[i]-peak).clamp(-3.,0.)
                        +p[11]*(bias[i]-best).clamp(-2.,0.)+p[12];
                    gains[i]=2./(1.+(-v).exp());
                }
            }
            for i in valid {z[i]+=gains[i]*bias[i];}""",
    )


if __name__ == "__main__":
    dst = WORK / "examples/roll142.rs"
    dst.write_text(patch(dst.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll142",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
