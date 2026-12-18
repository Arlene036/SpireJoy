"""Re-execute recorded simulator actions to measure player Strength at event boundaries."""

import argparse
import subprocess
from pathlib import Path

from horizon_collect import PIN, SOURCE, WORK
from v9_collect import digest

ROOT = Path("runs/rise")
BINARY = WORK / "target/release/examples/rise"
REPLAY = """
fn replay(role:&str,seed:&str) -> io::Result<()> {
    let character = parse_character(role).unwrap();
    let fresh = E2eEnv::over_run(
        new_run_from_game_seed_for(seed, character, 10).unwrap(),
        seed.parse().unwrap()
    );
    for row in io::stdin().lines() {
        let actions: Vec<usize> = serde_json::from_str(&row?)?;
        let mut env = fresh.clone();
        let mut log = History::default();
        let mut step = log.advance(&mut env, None);
        for a in actions {
            assert!(matches!(step,Step::Decision(_)));
            step = log.advance(&mut env, Some(a));
        }
        let Step::Terminal(t)=step else {panic!("truncated replay")};
        assert!(matches!(t.outcome,"won"|"lost"));
        let deck: Vec<_> = env.rm().run_state.master_deck.iter()
            .map(|x| (x.card_id.to_python_name(), x.upgraded)).collect();
        println!("{}",json!({"bosses":log.fights,"deck":deck,"won":t.outcome=="won"}));
    }
    Ok(())
}
"""


def build():
    # Compile a private observer, keeping the original executable and its hashes intact.
    if digest(SOURCE) != PIN:
        raise ValueError("unsupported collector")
    (WORK / "examples").mkdir(exist_ok=True, parents=True)
    manifest = (
        Path("Cargo.toml").read_text().replace("../sts2-rs/", "../../../../sts2-rs/")
    )
    for p, content in [
        (WORK / "Cargo.toml", manifest),
        (WORK / "Cargo.lock", Path("Cargo.lock").read_text()),
    ]:
        if p.exists() and p.read_text() != content:
            raise ValueError("different observer workspace")
        if not p.exists():
            p.write_text(content)
    text = SOURCE.read_text()
    for src, dst in [
        (
            "s.player.block, detail]",
            "s.player.block, detail, s.player_power_amount(sts2_core::PowerKind::Strength)]",
        ),
        ('"events":[],"turns":0', '"events":[],"strength":[],"turns":0'),
        ("for e in events.drain(..)", "for mut e in events.drain(..)"),
        (
            "let dest = self.fights",
            """let point = e.as_array_mut().unwrap().pop().unwrap();
            self.fights.get_mut(&i).unwrap()["strength"].as_array_mut().unwrap().push(point);
            let dest = self.fights""",
        ),
        (
            "        step\n    }\n}",
            """        if let Some(i) = self.current {
            if previous != Some(i) {
                let b = self.fights.get_mut(&i).unwrap();
                b["opening_index"]=json!(b["events"].as_array().unwrap().len()-1);
            }
        }
        step
    }
}""",
        ),
        ("fn main() -> io::Result<()> {", REPLAY + "\nfn main() -> io::Result<()> {"),
        (
            "// Counterfactual evaluation.",
            """if args.len()==4 && args[1]=="replay" { return replay(&args[2], &args[3]); }
        // Counterfactual evaluation.""",
        ),
    ]:
        if text.count(src) != 1:
            raise ValueError(src)
        text = text.replace(src, dst)
    dest = WORK / "examples/rise.rs"
    dest.write_text(text)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", dest], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--locked",
            "--example",
            "rise",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    if p.parse_args().build:
        build()
