"""Generate a train-only retry runner and matched three-stream draft sweeps."""

import subprocess

from g32_build import BUILD
from g32_build import TARGET as SOURCE

TARGET = SOURCE.with_name("scratch34.rs")
BIN = BUILD / "target/release/examples/scratch34"


def patch(src):
    def change(a, b):
        nonlocal src
        if src.count(a) != 1:
            raise ValueError(a)
        src = src.replace(a, b)

    change("struct Root {", "struct Root { rng:u64,")
    change(
        "d.act,\n                                Root {",
        "d.act,\n                                Root { rng:path.rng,",
    )
    change('"sweep" => 0..1,', '"sweep" => 0..3,')
    change(
        "let stream = next(&mut streams);",
        "let stream=if rep==0 {r.rng} else {next(&mut streams)};",
    )
    change(
        "let mut batches = BTreeMap::new();",
        """
    let retries=std::env::var("SPIRE_RETRY34").map_or(0,|v|v.parse::<usize>().unwrap());
    let mut tries = BTreeMap::new();
    if retries>0 { assert!(mode=="cal" && reps==0 && !probe && path.first.is_none()); }
    let mut batches = BTreeMap::new();""",
    )
    change('"practice":batches,', '"practice":batches,"retry":tries,')
    change(
        "                    if reps > 0 {",
        """
      if retries>0 {
        if let Some(v)=&d.combat {
          if let std::collections::btree_map::Entry::Vacant(slot)=tries.entry(v.fight){
            let mut stream=path.rng ^ 0xe9681ae89;
            let mut chosen=0;
            let mut attempts=0;
            let mut solved=false;
            for i in 0..retries {
                let init=if i==0 {path.rng} else {next(&mut stream)};
                let result=self.practice(&path,&d,init,&mut extra_writer,false)?;
                attempts+=1;
                if result[2]==true { path.rng=init; chosen=i; solved=true; break; }
            }
            slot.insert((attempts, chosen,solved));
          }
        }
      }
                    if reps > 0 {""",
    )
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
            "scratch34",
            "--locked",
            "--offline",
            "--release",
            "-j",
            "3",
        ],
        cwd=BUILD,
        check=True,
    )


if __name__ == "__main__":
    build()
