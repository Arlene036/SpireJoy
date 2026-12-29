"""Conditional relaxation of combat search on the first two turns."""

import subprocess

from g39_build import WORK, one
from g80_mix import patch as previous
from g80_search import configured as screen

BIN = WORK / "target/release/examples/safe80"


def configured(f, h, s, stream, horizon, mode, graph=True, audit=False):
    if horizon not in ("safe", "old"):
        raise ValueError(horizon)
    c, e = screen(f, h, s, stream, "old", mode, graph, audit)
    c[0] = BIN
    if horizon == "safe":
        e["SPIRE_BLIND51"] = "3,4,30,110,130,150,39,4"
    return c, e


def patch(source):
    s = previous(source)
    s = s.replace("(28..=38).contains", "(28..=39).contains").replace(
        "(35..=38).contains", "(35..=39).contains"
    )
    anchor = "let mut after=vec![None;actions.len()];"
    s = one(
        s, anchor, "let mut protected=vec![(0,0,0);actions.len()];\n        " + anchor
    )
    s = one(
        s,
        "for ((a,q),dst) in actions.iter().zip(&mut best).zip(&mut after){",
        "for (index,((a,q),dst)) in actions.iter().zip(&mut best).zip(&mut after).enumerate(){",
    )
    s = one(
        s,
        "*dst=result;",
        """*dst=result;
                    let r=OUT50.with(|c|c.get());
                    protected[index]=(r.blocks,r.kills,r.spent);""",
    )
    anchor = "for (i,q) in best.iter_mut().enumerate(){"
    s = one(
        s,
        anchor,
        """let leader=best.iter().position(|v|*v==peak).unwrap();
                let top=protected[leader];
                """
        + anchor,
    )
    return one(
        s,
        "37|38 if eligible=>36,",
        """37|38 if eligible=>36,
                        39 if w.round<=2 && safe[i] && safe[leader] &&
                            protected[i].0>=top.0 && protected[i].1>=top.1 &&
                            protected[i].2==0 && !matches!(actions[i],
                                Action::EndTurn|Action::DrinkPotion{..}|Action::UsePotion{..})=>36,""",
    )


if __name__ == "__main__":
    p = WORK / "examples/safe80.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "safe80",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
