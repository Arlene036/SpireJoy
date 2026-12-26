"""Private simulator build. Preserve the original runner and its training inputs."""

import shutil
import subprocess

from g38_build import BUILD, TARGET
from g39_bank import OUT

ROOT = OUT / "fast"
WORK = ROOT / "build"
BIN = WORK / "target/release/examples/scratch39"
CORE = ROOT / "engine/crates/sts2-e2e/src/net.rs"


def one(text, left, right):
    if text.count(left) != 1:
        raise ValueError(left)
    return text.replace(left, right)


def patch_core(text):
    i = text.index("    fn forward_row_inner(")
    j = text.index("    }\n", text.index("Ok(self.heads(", i)) + 6
    method = one(
        text[i:j],
        "fn forward_row_inner(&self, row: &PolicyRow)",
        "pub fn graph39(&self, row: &PolicyRow, edges:&[[f32;10]], w:&[[f32;32];10])",
    )
    method = one(
        method,
        "let q = if i + 1 == nl",
        """
            if i+1==nl {
                assert_eq!(self.d,32);
                assert_eq!(edges.len(),ix.cls_pos.len());
                for (p,e) in ix.cls_pos.iter().zip(edges){
                    for (scale,v) in e.iter().zip(w){
                        if *scale!=0. {
                            for (a,b) in x[p*32..(p+1)*32].iter_mut().zip(v){*a+=scale*b;}
                        }
                    }
                }
            }
            let q = if i + 1 == nl""",
    )
    return text[:i] + method + text[i:]


def patch_runner(text):
    text = one(
        text,
        "let mut batches = BTreeMap::new();",
        """
        let visitor=std::env::var_os("SPIRE_VISITOR39").map(|folder|{
            let d=std::path::PathBuf::from(folder);
            Actor{
                build:E2eNet::from_bytes(&std::fs::read(d.join("build.e2ew")).unwrap()).unwrap(),
                combat:E2eNet::from_bytes(&std::fs::read(d.join("combat.e2ew")).unwrap()).unwrap(),
                draft:None,replay_root:None,
            }
        });
        let mut batches = BTreeMap::new();""",
    )
    text = one(
        text,
        'if matches!(view.room, "elite" | "boss")\n                                && !batches',
        """if matches!(view.room,"elite"|"boss")
                                && (visitor.is_none() || (view.room=="boss" && d.act==1 && batches.is_empty()))
                                && !batches""",
    )
    text = one(
        text,
        "let t = self.practice(",
        """let agent=if i==0 {self} else {visitor.as_ref().unwrap_or(self)};
                                    let t = agent.practice(""",
    )
    text = one(
        text,
        "let w: [f32; 10] = serde_json",
        """if !self.model["context39"].is_null() && x.iter().flatten().any(|&v| v!=0.) {
                let w:[[f32;32];10]=serde_json::from_value(self.model["context39"].clone()).unwrap();
                *z=_net.graph39(_row,&x,&w).unwrap().0;
            }
            let w: [f32; 10] = serde_json""",
    )
    return text


def build():
    engine = ROOT / "engine"
    if not engine.exists():
        shutil.copytree(
            BUILD.parent / "engine",
            engine,
            ignore=shutil.ignore_patterns("target", ".git"),
        )
    examples = WORK / "examples"
    examples.mkdir(exist_ok=True, parents=True)
    for f in ("Cargo.toml", "Cargo.lock", "build.rs", "examples/solo.json"):
        shutil.copyfile(BUILD / f, WORK / f)
    CORE.write_text(patch_core((BUILD.parent / CORE.relative_to(ROOT)).read_text()))
    runner = examples / "scratch39.rs"
    runner.write_text(patch_runner(TARGET.read_text()))
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", runner], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--release",
            "--example",
            "scratch39",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )


if __name__ == "__main__":
    build()
