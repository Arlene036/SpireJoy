"""Generate a private runner with status observations and a configurable combat reservoir."""

import subprocess

from g28_build import BUILD
from g28_build import TARGET as SOURCE

TARGET = SOURCE.with_name("scratch30.rs")
BIN = BUILD / "target/release/examples/scratch30"


def patch(text):
    def change(a, b):
        nonlocal text
        if text.count(a) != 1:
            raise ValueError(a)
        text = text.replace(a, b)

    change(
        "let mut args: Vec<_> =",
        "DETAIL.set(true);\n    let mut args: Vec<_> =",
    )
    change(
        "E::CardPlayStarted { .. } | E::CardPlayFinished { .. } => {",
        "E::CardPlayStarted { .. } | E::CardPlayFinished { .. } | E::CardDrawn { from_hand_draw: false, .. } => {",
    )
    change(
        'variants.push(json!([a, b["cleared"], events]));',
        'let seen = &b["observed"].as_array().unwrap()[r.before..]; variants.push(json!([a, b["cleared"], events, seen]));',
    )
    change(
        "let mut picks = vec![];", "let mut picks = vec![]; let mut completed = vec![];"
    )
    change('"picks":picks,', '"picks":picks,"completed":completed,')
    change(
        "picks.push(json!([d.act,",
        "assert!(path.history.current.is_none()); completed.push(path.history.fights.len()); picks.push(json!([d.act,",
    )
    # Keep one state per ordinary combat and up to K uniform distinct states per
    # elite/boss. Storage is bounded by the last two eligible encounters.
    i = text.index("if self.entries.last().is_none_or")
    j = text.index("let b = &path.history.fights[&view.fight];", i)
    change(
        text[i:j],
        """
        if self.entries.last().is_none_or(|r| r.fight != view.fight) {
            if let (Some(first), Some(last)) = (self.entries.first(),self.entries.last()) {
                if first.fight != last.fight {
                    let previous=last.fight;
                    self.entries.retain(|r|r.fight==previous);
                }
            }
            self.seen=0;
        }
        self.seen += 1;
        let hard=matches!(path.history.fights[&view.fight]["room"].as_str(),Some("elite"|"boss"));
        let k=if hard && std::env::var_os("SPIRE_HARD30").is_some(){5}else{1};
        let where_to=(next(&mut self.schedule) % self.seen as u64) as usize;
        if self.seen>k {
            if where_to>=k {return;}
            self.entries.remove(self.entries.len()-k+where_to);
        }
    """,
    )
    return text


def build():
    TARGET.write_text(patch(SOURCE.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", TARGET], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--example",
            "scratch30",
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
