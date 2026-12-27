"""Per-family exploration, after graph and combat offsets, before selection and logging."""

import subprocess

from g39_build import WORK, one
from g56_mix import patch as original

BIN = WORK / "target/release/examples/families60"


def patch(src):
    old = '                    let c = if mode == "eval" || mode == "panel" {'
    return one(
        original(src),
        old,
        r"""
                    let family60 = if row.is_combat {0} else if d.dtype==dt::CARD_REWARD {1} else {2};
                    thread_local!{
                        static TEMP60: [f32;3]={
                            let cfg=std::env::var("SPIRE_FAMILIES60").unwrap_or_else(|_|"1,1,1".to_string());
                            let t:Vec<f32>=cfg.split(',').map(|u|u.parse::<f32>().unwrap()).collect();
                            assert!(t.iter().all(|x|x.is_finite() && *x>0.));
                            t.try_into().unwrap()
                        };
                    }
                    let t60=TEMP60.with(|t| t[family60]);
                    for val in &mut z {*val/=t60;}
"""
        + old,
    )


if __name__ == "__main__":
    f = WORK / "examples/families60.rs"
    f.write_text(patch(f.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "families60",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
