"""Sample combat and draft alternatives at unassisted late-game states."""

import subprocess

from g39_build import WORK, one
from g48_branch import patch as prior

BIN = WORK / "target/release/examples/frontier49"


def patch(src):
    src = prior(src)
    start = src.index(
        "                        let kind=&row.cls_kind;\n                        let eligible=match group"
    )
    end = src.index("                            seen[i]+=1;", start)
    src = (
        src[:start]
        + """
                        // The act-I cohort is fixed by the opening index before the screen.
                        let eligible=d.act>1 || group==1;
                        let boss=d.combat.as_ref().is_some_and(|v| v.room=="boss");
                        let early=d.combat.as_ref().is_some_and(|v| v.turn<=2);
                        if eligible && (d.dtype==10 || d.dtype==1 && (boss || d.act>1)) {
                            let kind=if d.dtype==10 {0} else if boss {1} else if early {2} else {3};
                            let i=(d.act as usize-1)*4+kind;
"""
        + src[end:]
    )
    src = one(src, "let mut seen=[0u64;3];", "let mut seen=[0u64;12];")
    src = one(src, "roots.insert(d.act,Root{", "roots.insert(i as u8,Root{")
    src = one(
        src, "r.index, act, rep, a, r.n,r.room", "r.index, act/4+1, rep, a, r.n,r.room"
    )
    src = one(
        src,
        "dtype != dt::CARD_REWARD && !force.contains(&idx)",
        "!force.contains(&idx)",
    )
    return src


if __name__ == "__main__":
    p = WORK / "examples/frontier49.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "frontier49",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
