"""Project the graph onto the conditional card distribution without moving skip."""

import subprocess

from g39_build import WORK, one
from g68_mix import patch

BIN = WORK / "target/release/examples/rank69"
# Insert just before the research runner saves final logits for the menu.
RANK = r"""
            if let Ok(value)=std::env::var("SPIRE_CARD_TEMP69") {
                let temp:f32=value.parse().unwrap();
                assert!(temp.is_finite() && temp>0.);
                let cards:Vec<_>=offers.iter().enumerate()
                    .filter_map(|(i,o)|if o.0==17{Some(i)}else{None}).collect();
                if !cards.is_empty(){
                    let raw_mass=super::logsum47(&raw,&cards);
                    for &i in &cards { z[i]/=temp; }
                    let norm=super::logsum47(z,&cards);
                    for &i in &cards { z[i]=z[i]-norm+raw_mass; }
                    let old=super::softmax(&raw);
                    let new=super::softmax(z);
                    for (i,o) in offers.iter().enumerate(){
                        if o.0!=17 {assert!((old[i]-new[i]).abs()<1e-5);}
                    }
                }
            }
"""


def build():
    p = WORK / "examples/rank69.rs"
    anchor = "            let delta: Vec<_> = z.iter().zip(&raw).map(|(a, b)| a - b).collect();"
    p.write_text(
        one(patch(p.with_name("scratch39.rs").read_text()), anchor, RANK + anchor)
    )
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "rank69",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
