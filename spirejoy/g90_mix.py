"""Isolate depth from the combat regret transform. No policy or game rule changes."""

import subprocess

from g39_build import WORK, one
from g74_mix import patch as previous

BIN = WORK / "target/release/examples/roll90"
MODES = {"old": 33, "long": 35, "soft": 36, "both": 37}


def configure(cmd, env, mode):
    cfg = env["SPIRE_BLIND51"].split(",")
    if cfg[6:] != ["33", "4"] or env["SPIRE_EXTRA54"] != "65":
        raise ValueError("unknown combat policy")
    cfg[6] = str(MODES[mode])
    env["SPIRE_BLIND51"] = ",".join(cfg)
    cmd[0] = BIN
    return cmd, env


def patch(s):
    s = previous(s)
    marker = "(28..=34).contains(&cfg[6])"
    if s.count(marker) != 2:
        raise ValueError("unexpected depth switches")
    s = s.replace(marker, "(28..=37).contains(&cfg[6])")
    s = one(
        s,
        "let width=if cfg[6]==30 {1}else{3};\n    for _ in 0..2 {",
        """let width=if cfg[6]==30 {1}else{3};
    let depth=if matches!(cfg[6],35|37){4}else{2};
    for _ in 0..depth {""",
    )
    s = one(s, "matches!(cfg[6],33|34)", "matches!(cfg[6],33..=37)")
    return one(
        s,
        """let limit=if cfg[6]==33 {108}else{54};
            for x in &mut best{*x=(*x-peak).max(-limit);}""",
        """let limit=if cfg[6]==34 {54}else{108};
            for x in &mut best{
                let d=i64::from(peak)-i64::from(*x);
                let gap=if matches!(cfg[6],36|37){
                    // Monotone, ~linear near zero. Preserve severe tactical vetoes.
                    (d*120+(120+d)/2)/(120+d)
                }else{d};
                *x=-(gap.min(limit) as i32);
            }""",
    )


if __name__ == "__main__":
    p = WORK / "examples/roll90.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll90",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
