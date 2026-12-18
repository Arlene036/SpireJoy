"""Compile the graph adapter in an isolated copy, leaving pinned simulators intact."""

import shutil
import subprocess
from pathlib import Path

from g6_build import BUILD, HEAD, replace
from g7_controls import OUT
from kg_run import digest

WORK = OUT / "build"
ENGINE = OUT / "engine"
NET = Path("crates/sts2-e2e/src/net.rs")
BIN = WORK / "target/release/examples/embedded"
ADAPTER = Path("knowledge/adapter.rs")


def engine():
    src = BUILD.parent / "engine"
    if not ENGINE.exists():
        shutil.copytree(src, ENGINE, symlinks=True)
    target = ENGINE / NET
    if target.samefile(src / NET):
        raise ValueError("expected independent copy")
    text = (src / NET).read_text()
    # Inject the new input at the boundary after the shared trunk.
    start = text.index("    fn forward_row_inner(")
    end = text.index("    ///", start)
    extra = replace(
        text[start:end],
        [
            (
                "    fn forward_row_inner(&self, row: &PolicyRow)",
                """    /// Add contextual features to visible candidate positions before the last block.
    pub fn forward_with_relations(&self, row: &PolicyRow, updates: &[[f32;256]], gain:f32)""",
            ),
            (
                "            let q = if i + 1 == nl",
                """            if i + 1 == nl {
                assert_eq!(self.d,256);
                assert_eq!(updates.len(),ix.cls_pos.len());
                let norms:Vec<_>=ix.cls_pos.iter().map(|p|{
                    let token=&x[p*256..(p+1)*256];
                    (token.iter().map(|v|v*v).sum::<f32>()/256.).sqrt()
                }).collect();
                for ((p,v),norm) in ix.cls_pos.iter().zip(updates).zip(norms){
                    for (a,u) in x[p*256..(p+1)*256].iter_mut().zip(v) {
                        *a+=norm*gain*u;
                    }
                }
            }
            let q = if i + 1 == nl""",
            ),
        ],
    )
    target.write_text(text[:start] + extra + text[start:])
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", target], check=True)


def build():
    engine()
    ex = WORK / "examples"
    ex.mkdir(parents=True, exist_ok=True)
    for f in ("Cargo.lock", "Cargo.toml", "examples/solo.json"):
        shutil.copyfile(BUILD / f, WORK / f)
    src = (BUILD / "examples/relate.rs").read_text()
    txt = (
        src[: src.index("        pub fn apply(")]
        + "    }\n"
        + HEAD.read_text().split("fn relation(")[0]
        + ADAPTER.read_text()
        + "\n}\n"
    )
    i = txt.index("                        let raw = z.clone();")
    j = txt.index('                        if mode == "cal"', i)
    txt = (
        txt[:i]
        + """kg.augment(writer.count,&offers,&row,self.draft.as_ref().unwrap_or(&self.build),&mut z,d.act);
"""
        + txt[j:]
    )
    path = ex / "embedded.rs"
    path.write_text(txt)
    subprocess.run(["rustfmt", "+1.99.1", "--edition", "2021", path], check=True)
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--offline",
            "--locked",
            "--release",
            "--example",
            "embedded",
            "-j",
            "5",
        ],
        cwd=WORK,
        check=True,
    )
    print(digest(BIN))


if __name__ == "__main__":
    build()
