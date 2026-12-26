"""Collect training-only paired combat panels from a local copy of the sweep runner."""

import subprocess

from g34_build import BUILD, TARGET
from g39_build import one

BIN = BUILD / "target/release/examples/scratch44"


def patch(src):
    # Independent reservoirs spanning a run, without action- or card-specific filters.
    begin = src.index("        if self.entries.last().is_none_or")
    end = src.index("        let b = &path.history", begin)
    src = (
        src[:begin]
        + """
        self.seen += 1;
        let k=3;
        let slot=(next(&mut self.schedule) % self.seen as u64) as usize;
        if self.seen>k {
            if slot>=k { return; }
            self.entries.swap_remove(slot);
        }
"""
        + src[end:]
    )
    replacements = [
        (
            "        let reps = if path.first.is_none()",
            """
        let mut choices=CombatPanel{seen:0,schedule:path.rng^0x24a25c73,entries:vec![]};
        let reps = if path.first.is_none()""",
        ),
        (
            "panel.consider(&path, view, writer.count, &z, c);",
            """let which=if d.dtype==dt::COMBAT_CHOICE { &mut choices }else{ &mut panel };
                            which.consider(&path, view, writer.count, &z, c);""",
        ),
        (
            "let outcomes = panel.settle",
            "panel.entries.append(&mut choices.entries);\n                    let outcomes = panel.settle",
        ),
        (
            "let mut variants = vec![];",
            """let mut variants = vec![];
                let mut stream=r.stream ^ 0xea5260c831;
                for repeat in 0..3 {
                    let state=if repeat==0 {r.stream} else {next(&mut stream)};""",
        ),
        ("let mut rng = r.stream;", "let mut rng=state; let mut capped=false;"),
        ("if a == r.action {", "if repeat==0 && a == r.action {"),
        (
            "let step = log.advance(&mut env, Some(c));\n                        if let Step::Terminal(t) = &step {",
            """let step = log.advance(&mut env, Some(c));
                        if let Step::Terminal(t) = &step {
                            capped=t.outcome=="capped";""",
        ),
        (
            'variants.push(json!([a, b["cleared"], events, seen]));',
            'variants.push(json!([repeat,a,b["cleared"],events,seen,capped]));\n                }',
        ),
        (
            "let mut budget = if natural { [12usize, 20usize] } else { [4; 2] };",
            "let mut budget=[0usize;2];",
        ),
    ]
    for a, b in replacements:
        src = one(src, a, b)
    return src


def build():
    path = TARGET.with_name("scratch44.rs")
    path.write_text(patch(TARGET.with_name("scratch43.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "scratch44",
            "--locked",
            "--offline",
            "--release",
            "-j",
            "4",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
