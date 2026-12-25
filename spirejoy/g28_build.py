"""Generate a combat-fork extension of the audited sampled runner in its private build tree."""

import subprocess
from pathlib import Path

from g27_build import BUILD
from g27_build import TARGET as SOURCE

TARGET = SOURCE.with_name("scratch28.rs")
BIN = BUILD / "target/release/examples/scratch28"


def patch(src):
    def change(a, b):
        nonlocal src
        if src.count(a) != 1:
            raise ValueError("unexpected base runner: " + a)
        src = src.replace(a, b)

    change(
        "struct Root {", Path("knowledge/combat28.rs").read_text() + "\nstruct Root {"
    )
    change(
        "        let mut visits =",
        """        let probe = path.first.is_none() && std::env::var_os("SPIRE_COMBAT_PANEL").is_some();
        let mut panel = CombatPanel { seen:0, schedule:path.rng ^ 0x6f1a85064, entries:vec![] };
        let mut visits =""",
    )
    change(
        "                    writer.finish(path.first.is_none())?;",
        """                    let outcomes=panel.settle(self,&path.history);
                    let force=panel.entries.iter().map(|r|r.index).collect::<Vec<_>>();
                    writer.finish(path.first.is_none(), &force)?;""",
    )
    change(
        'let mut result = json!({"won":t.outcome',
        'let mut result = json!({"combat_panel":outcomes,"won":t.outcome',
    )
    change(
        "fn finish(&mut self, natural: bool)",
        "fn finish(&mut self, natural: bool, force:&[usize])",
    )
    change(
        "} else if !natural || dtype != dt::CARD_REWARD {",
        "} else if !natural || (dtype != dt::CARD_REWARD && !force.contains(&idx)) {",
    )
    change(
        "                    counts[usize::from(row.is_combat)] += 1;",
        """                    if probe && row.is_combat {
                        if let Some(view)=&d.combat {
                            panel.consider(&path,view,writer.count,&z,c);
                        }
                    }
                    counts[usize::from(row.is_combat)] += 1;""",
    )
    change("kg.order = path.order;", "kg.order = std::mem::take(&mut path.order);")
    return src


def build():
    TARGET.write_text(patch(SOURCE.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TARGET], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "scratch28",
            "--locked",
            "--offline",
            "--release",
            "-j",
            "2",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
