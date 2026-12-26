"""Replay a searched path exactly, then release each alternative to the public actor."""

import subprocess

from g39_build import WORK, one
from g49_branch import patch as parent

BIN = WORK / "target/release/examples/suffix50"


def patch(src):
    src = parent(src)
    src = one(
        src,
        "        let mut seen=[0u64;12];",
        r"""
        let mut seen=[0u64;192];
        let offset50=OFFSET50.get();
        let tape:Vec<usize>=if offset50.is_some(){
            serde_json::from_str(&std::env::var("SPIRE_PATH50").unwrap()).unwrap()
        }else{vec![]};
        """,
    )
    src = one(
        src,
        '                    if std::env::var_os("SPIRE_ROUTES47").is_some(){',
        r"""
                    let c=if let Some(first)=offset50 {
                        let a=tape[first+writer.count-start];
                        assert!(a<z.len());
                        a
                    }else{c};
                    if std::env::var_os("SPIRE_ROUTES47").is_some(){""",
    )
    src = one(
        src,
        "                let mut end = after.as_ref()",
        r"""
                OFFSET50.set(if rep==0 {Some(r.index+1)}else{None});
                let mut end = after.as_ref()""",
    )
    src = one(
        src,
        "let i=(d.act as usize-1)*4+kind;",
        r"""
                            let slot=if d.act==3 && d.dtype==1{
                                let v=d.combat.as_ref().unwrap();
                                4+v.fight*2+usize::from(v.turn>2)
                            }else{kind};
                            assert!(slot<64);
                            let i=(d.act as usize-1)*64+slot;""",
    )
    src = one(src, "r.index, act/4+1, rep", "r.index, act/64+1, rep")
    return (
        src
        + "\nthread_local!{static OFFSET50:std::cell::Cell<Option<usize>>=const{std::cell::Cell::new(Some(0))};}\n"
    )


if __name__ == "__main__":
    p = WORK / "examples/suffix50.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "suffix50",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
