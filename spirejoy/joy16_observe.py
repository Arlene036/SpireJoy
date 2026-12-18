"""Compile an isolated observer with synchronous draw and energy source records."""

import shutil
import subprocess
from pathlib import Path

from joy15_probe import PIN, SRC, TREE, WORK, replace
from v9_collect import digest

ROOT = Path("runs/joy16")
BUILD = ROOT / "build"
ENGINE = ROOT / "engine"
BINARY = BUILD / "target/release/examples/origin"

CAPTURE = r"""
    let origin=if matches!(detail[0].as_str(),Some("gain"|"draw")) {
        let (site,line,uid)=sts2_core::event_log::origin::current();
        let mut slot=None;
        if let Some(rel)=site.strip_prefix("relic_effects/").and_then(|x| x.strip_suffix(".rs")){
            let rel=rel.replace('_',"");
            let ids=s.relics.iter().filter(|r| !r.is_melted && format!("{:?}",r.kind).to_lowercase()==rel)
                   .map(|r|r.id.get()).collect::<Vec<_>>();
            if ids.len()==1{slot=Some(ids[0]);}
        }
        json!([site,line,uid,slot])
    } else {Value::Null};
"""
STORE = r"""
                let source=e.as_array_mut().unwrap().pop().unwrap();
                let dest=self.fights.get_mut(&i).unwrap();
                if dest.get("resources").is_none(){dest["resources"]=json!([]);}
                if !source.is_null(){
                    let j=dest["events"].as_array().unwrap().len();
                    dest["resources"].as_array_mut().unwrap().push(json!([j,source]));
                }
"""


def generate():
    if digest(SRC) != PIN:
        raise ValueError("observer mismatch")
    (BUILD / "examples").mkdir(parents=True, exist_ok=True)
    ENGINE.mkdir(exist_ok=True)
    with (ROOT / "tree.tar").open("wb") as f:
        subprocess.run(
            ["git", "-C", "..", "archive", "--format=tar", TREE], stdout=f, check=True
        )
    subprocess.run(["tar", "-xf", ROOT / "tree.tar", "-C", ENGINE], check=True)
    (ROOT / "tree.tar").unlink()
    (BUILD / "Cargo.toml").write_text(
        (WORK / "Cargo.toml").read_text().replace("../../../../sts2-rs", "../engine")
    )
    shutil.copyfile(WORK / "Cargo.lock", BUILD / "Cargo.lock")
    core = ENGINE / "crates/sts2-core/src"
    module = core / "event_log.rs"
    module.write_text(
        module.read_text()
        + "\npub mod origin {\n"
        + Path("probes/origin.rs").read_text()
        + "\n}\n"
    )
    for file, receiver, declarations in [
        (
            "lib.rs",
            "self",
            [
                "pub fn gain_energy(&mut self, amount: i32) {",
                "pub fn draw_into_hand(&mut self, n: i32) -> usize {",
                "pub fn draw_into_hand_card_effect(&mut self, n: i32) -> usize {",
            ],
        ),
        (
            "cards.rs",
            "state",
            [
                "pub fn draw_via_state(state: &mut crate::CombatState, n: i32) -> usize {",
                "pub fn draw_own_via_state(state: &mut crate::CombatState, n: i32) -> OwnDraw {",
            ],
        ),
    ]:
        path = core / file
        path.write_text(
            replace(
                path.read_text(),
                [
                    (
                        fn,
                        "#[track_caller]\n"
                        + fn
                        + f"\nlet _resource_scope=crate::event_log::origin::scope({receiver},std::panic::Location::caller());",
                    )
                    for fn in declarations
                ],
            )
        )
    # These are simulator locations on the pinned tree, used for power lineage.
    hooks = (core / "hooks.rs").read_text().splitlines()
    if not all("draw_into_hand_card_effect" in hooks[i - 1] for i in (18886, 19962)):
        raise ValueError("unverified hooks")


def build():
    code = replace(
        SRC.read_text(),
        [
            (
                "    EVENTS.with(|q| {\n        q.borrow_mut().push",
                CAPTURE + "    EVENTS.with(|q| {\n        q.borrow_mut().push",
            ),
            (
                "                    .collect::<Vec<_>>()\n            ]\n        ]))",
                "                    .collect::<Vec<_>>()\n            ],origin\n        ]))",
            ),
            (
                "                let extra = e.as_array_mut().unwrap().pop().unwrap();",
                STORE
                + "                let extra = e.as_array_mut().unwrap().pop().unwrap();",
            ),
        ],
    )
    example = BUILD / "examples/origin.rs"
    example.write_text(code)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", example], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--offline",
            "--locked",
            "-j",
            "3",
            "--example",
            "origin",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    generate()
    build()


def check_scope():
    """Test against the same engine without changing the evaluation binary."""
    checks = ROOT / "checks"
    (checks / "src").mkdir(parents=True, exist_ok=True)
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(BUILD / name, checks / name)
    shutil.copyfile("probes/origin_checks.rs", checks / "src/lib.rs")
    for cmd in (["nextest", "run", "--workspace"], ["test", "--workspace", "--doc"]):
        subprocess.run(
            [
                "cargo",
                "+1.99.1",
                *cmd,
                "--locked",
                "--offline",
                "--release",
                "-j",
                "2",
                "--target-dir",
                "../build/target",
            ],
            cwd=checks,
            check=True,
        )
