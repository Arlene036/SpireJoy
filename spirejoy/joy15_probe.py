"""Generate a boss-only intervention runner without changing any deployed crate."""

import shutil
import subprocess
from pathlib import Path

from joy15_replay import CAPTURE, CHECK, PIN, SRC, VERIFY, WORK
from v9_collect import digest

ROOT = Path("runs/joy15")
BUILD = ROOT / "build"
RUNNER = BUILD / "target/release/examples/joy15"
ENGINE = ROOT / "engine"
TREE = "51ce8e635c378200c8fdb35a5ce31486ff517837"


def replace(text, patches):
    for before, after in patches:
        if text.count(before) != 1:
            raise ValueError("source drift at " + before)
        text = text.replace(before, after)
    return text


def generate():
    if digest(SRC) != PIN:
        raise ValueError("pinned observer source required")
    (BUILD / "examples").mkdir(exist_ok=True, parents=True)
    manifest = (WORK / "Cargo.toml").read_text()
    (BUILD / "Cargo.toml").write_text(
        manifest.replace("../../../../sts2-rs", "../engine")
    )
    shutil.copyfile(WORK / "Cargo.lock", BUILD / "Cargo.lock")
    ENGINE.mkdir(exist_ok=True)
    # Archive tracked engine files only. No asset copies, no changes to the worktree.
    with (ROOT / "src.tar").open("wb") as f:
        subprocess.run(
            ["git", "-C", "..", "archive", "--format=tar", TREE], stdout=f, check=True
        )
    subprocess.run(["tar", "-xf", ROOT / "src.tar", "-C", ENGINE], check=True)
    (ROOT / "src.tar").unlink()

    core = ENGINE / "crates/sts2-core/src"
    hooks = core / "event_log.rs"
    hooks.write_text(
        hooks.read_text()
        + '\n#[cfg(feature = "event-observer")]\npub mod joy_probe {\n'
        + Path("probes/switch.rs").read_text()
        + "\n}\n"
    )
    card = core / "card_effects.rs"
    anchor = "    let prev = state.resolving_card.replace(card_uid);\n    let out = dispatch(state, card_id, target);"
    card.write_text(
        replace(
            card.read_text(),
            [
                (
                    anchor,
                    "    if crate::event_log::joy_probe::block(card_uid.get()) {return EffectResult::Resolved;}\n"
                    + anchor,
                )
            ],
        )
    )
    bridge = ENGINE / "crates/sts2-content/src/run_bridge.rs"
    mirror = "    let mut relics = Vec::with_capacity(rs.relics.len());"
    flag = "is_melted: rs.melted_relics.contains(&relic_id)"
    bridge.write_text(
        replace(
            bridge.read_text(),
            [
                (
                    mirror,
                    "    sts2_core::event_log::joy_probe::enter(state.player.draw.iter().map(|u|u.get()));\n"
                    + mirror,
                ),
                (flag, flag + " || sts2_core::event_log::joy_probe::disable_slot(raw)"),
            ],
        )
    )


def build():
    check = CHECK.split("impl Actor")[0] + Path("probes/boss.rs").read_text()
    code = replace(
        SRC.read_text(),
        [
            (
                "writer.put(row, z, &h, &d, c)?;",
                "writer.put(row, z.clone(), &h, &d, c)?;",
            ),
            ("struct PathState {", check + "\nstruct PathState {"),
            (
                "let mut schedule =",
                'assert_eq!(mode,"eval"); let mut saved=BTreeMap::<usize, Snapshot>::new(); let mut schedule =',
            ),
            ("step = path.history.advance(&mut path.env, Some(c));", CAPTURE),
            (
                "writer.finish(path.first.is_none())?;",
                VERIFY.replace("self.verify_null(", "self.intervene("),
            ),
        ],
    )
    example = BUILD / "examples/joy15.rs"
    example.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", example], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "joy15",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    generate()
    build()
