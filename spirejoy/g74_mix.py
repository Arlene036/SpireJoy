"""Use a second readout of the identical build sequence for take probability."""

import subprocess

from g39_build import WORK, one
from g70_mix import patch as previous

BIN = WORK / "target/release/examples/roll74"
GATE = r"""
        if d.dtype==dt::CARD_REWARD && !row.is_combat {
            thread_local! {
                static GATE74: Option<E2eNet> = std::env::var_os("SPIRE_TAKE74")
                    .map(|f| E2eNet::from_bytes(&std::fs::read(f).unwrap()).unwrap());
            }
            GATE74.with(|source| {
                let Some(net)=source else{return;};
                let gate=net.forward_row(&row).unwrap().0;
                let ids:Vec<_>=row.cls_kind.iter().enumerate()
                    .filter_map(|(i,&k)|if k==17{Some(i)}else{None}).collect();
                if !ids.is_empty() {
                    let shift=logsum47(&gate,&ids)-logsum47(&z,&ids);
                    for (i,&k) in row.cls_kind.iter().enumerate(){
                        z[i]=if k==17 {z[i]+shift}else{gate[i]};
                    }
                }
            });
        }
"""


def patch(s):
    marker = "        if !row.is_combat && d.dtype!=dt::CARD_REWARD {"
    return one(previous(s), marker, GATE + marker)


if __name__ == "__main__":
    p = WORK / "examples/roll74.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll74",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
