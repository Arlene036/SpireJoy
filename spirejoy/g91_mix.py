"""Delay filtering of the four sampled first turns. Leave the Long control intact."""

import subprocess

from g39_build import WORK, one
from g90_mix import configure as parent
from g90_mix import patch as original

BIN = WORK / "target/release/examples/roll91"


def configure(cmd, env, mode):
    parent(cmd, env, "long")
    if mode == "retain":
        env["SPIRE_BLIND51"] = "3,4,30,110,130,150,38,4"
    elif mode == "none":
        env["SPIRE_BLIND51"] = "0,4,30,110,130,150,35,4"
    elif mode != "long":
        raise ValueError("unknown search mode")
    cmd[0] = BIN
    return cmd, env


def patch(s):
    s = original(s)
    if s.count("(28..=37).contains(&cfg[6])") != 2:
        raise ValueError("depth test changed")
    s = s.replace("(28..=37).contains(&cfg[6])", "(28..=38).contains(&cfg[6])")
    s = one(s, "matches!(cfg[6],35|37)", "matches!(cfg[6],35|37|38)")
    s = one(s, "matches!(cfg[6],33..=37)", "matches!(cfg[6],33..=38)")
    s = one(
        s,
        "let mut after=vec![None;actions.len()];",
        """let mut after=vec![None;actions.len()];
        let mut alternatives=Vec::new();""",
    )
    s = one(
        s,
        "for ((a,q),dst) in actions.iter().zip(&mut best).zip(&mut after){",
        "for (j,((a,q),dst)) in actions.iter().zip(&mut best).zip(&mut after).enumerate(){",
    )
    s = one(
        s,
        """if score>*q{
                    *q=score;
                    *dst=result;
                }""",
        """if score>*q{
                    if cfg[6]==38 && *q!=i32::MIN {
                        alternatives.push((j,*q,dst.take()));
                    }
                    *q=score;
                    *dst=result;
                } else if cfg[6]==38 {
                    alternatives.push((j,score,result));
                }""",
    )
    return (
        one(
            s,
            """        if cfg[7]==4 && matches!(cfg[6],33..=38){""",
            """        if cfg[7]==4 && cfg[6]==38 {
            // Use the reference top line per action, not the surviving challengers,
            // to define a common baseline. Never advance the outer world's RNG.
            assert_eq!(alternatives.len(),actions.len()*(cfg[1]-1) as usize);
            let seed=salt^0xefbea3aff132259d;
            let mut evaluated=0;
            let mut changed=0;
            for (j,q,state) in alternatives {
                if q+144<=best[j] { continue; }
                let bonus=multi70(state,cfg,seed);
                evaluated+=1;
                let candidate=q+(bonus-mid91).clamp(-144,144);
                if candidate>best[j] {best[j]=candidate; changed+=1;}
            }
            if std::env::var_os("SPIRE_COUNT91").is_some(){
                eprintln!("[{}, {}, {}]",actions.len(),evaluated,changed);
            }
        }
        if cfg[7]==4 && matches!(cfg[6],33..=38){""",
        )
        .replace(
            "if cfg[7]==4 && (28..=38).contains(&cfg[6]){",
            "let mut mid91=0; if cfg[7]==4 && (28..=38).contains(&cfg[6]){",
        )
        .replace(
            "let mid=sorted[sorted.len()/2];\n            for (v,bonus)",
            "let mid=sorted[sorted.len()/2]; mid91=mid;\n            for (v,bonus)",
        )
    )


if __name__ == "__main__":
    p = WORK / "examples/roll91.rs"
    src = patch(p.with_name("scratch39.rs").read_text())
    if src.count("mid91=") != 2:
        raise ValueError("future median not assigned")
    p.write_text(src)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll91",
            "--locked",
            "--offline",
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )
