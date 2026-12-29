"""Search ablations. Keep the packed observation and PPO score protocol intact."""

import subprocess

from g39_build import WORK, one
from g74_mix import patch as previous

BIN = WORK / "target/release/examples/roll80"


def patch(source):
    s = previous(source)
    if s.count("(28..=34).contains(&cfg[6])") != 2:
        raise ValueError("unexpected horizon switches")
    s = s.replace("(28..=34).contains(&cfg[6])", "(28..=38).contains(&cfg[6])")
    s = one(
        s,
        "let width=if cfg[6]==30 {1}else{3};\n    for _ in 0..2 {",
        """let width=if cfg[6]==30 {1}else{3};
    let steps=if matches!(cfg[6],36|38){4}else{2};
    for _ in 0..steps {""",
    )
    s = one(
        s,
        "let cap=if cfg[6]<=31 {54} else {144};",
        "let cap=if cfg[6]<=31 {54} else if matches!(cfg[6],36|38){432} else {144};",
    )
    s = one(
        s,
        "let gain:Vec<i32>=after.into_iter()",
        r"""
            let safe:Vec<_>=after.iter().map(Option::is_some).collect();
            let gain:Vec<i32>=after.into_iter()""",
    )
    mark = "                *v+=if cfg[6]==28{bonus}else{{"
    s = one(
        s,
        "            for (v,bonus) in best.iter_mut().zip(gain){\n" + mark,
        """            for (v,&bonus) in best.iter_mut().zip(&gain){
"""
        + mark,
    )
    key = "        if cfg[7]==4 && matches!(cfg[6],33|34){"
    boundary = s.index(key)
    cut = s.rindex("        }", 0, boundary)
    return (
        s[:cut]
        + r"""
            if (35..=38).contains(&cfg[6]){
                use sts2_core::Action;
                let peak=*best.iter().max().unwrap();
                for (i,q) in best.iter_mut().enumerate(){
                    // A trial ending nonterminal, a non-consumable play and
                    // at least median discounted future performance.
                    let eligible=safe[i] && gain[i]>=mid && !matches!(actions[i],
                        Action::EndTurn|Action::DrinkPotion{..}|Action::UsePotion{..});
                    let bound=match cfg[6]{
                        35=>36,
                        37|38 if eligible=>36,
                        _=>108,
                    };
                    *q=(*q-peak).max(-bound);
                }
            }
"""
        + s[cut:]
    )


if __name__ == "__main__":
    p = WORK / "examples/roll80.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll80",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
