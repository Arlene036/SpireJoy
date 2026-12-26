"""Create a training-only branch at a uniformly sampled legal decision within each act."""

import subprocess

from g39_build import WORK, one
from g47_runner import patch as parent

BIN = WORK / "target/release/examples/horizon48"


def patch(src):
    src = parent(src)
    src = one(
        src,
        "    n: usize,\n}\nstruct Writer",
        "    n: usize,\n    actual: usize,\n    room: Option<usize>,\n}\nstruct Writer",
    )
    i = src.index("                        // A sweep samples")
    j = src.index("                        let l = &self.build.header()", i)
    src = src[:i] + src[j:]
    src = one(
        src,
        "        let mut seen = 0u64;",
        """        let mut seen=[0u64;3];
        let group=std::env::var("SPIRE_GROUP48").unwrap().parse::<usize>().unwrap();""",
    )
    src = one(
        src,
        "                    writer.put(row, z, &h, &d, c)?;",
        """
                    if path.first.is_none() && z.len()>1 {
                        let kind=&row.cls_kind;
                        let eligible=match group{
                            0|1 => d.dtype==1,
                            2 => d.dtype==1 && kind.iter().any(|&k| k==4 || k==5),
                            3 => d.dtype==1 && row.cls_tok.iter().any(|&t|f45(&row,t as usize,17)>0.)
                                && row.cls_tok.iter().any(|&t|f45(&row,t as usize,16)>0.),
                            4 => d.dtype==9,
                            5 => d.dtype==15,
                            _=>unreachable!(),
                        };
                        if eligible {
                            let i=d.act as usize-1;
                            seen[i]+=1;
                            if next(&mut schedule).is_multiple_of(seen[i]){
                                roots.insert(d.act,Root{
                                  rng:path.rng,order:kg.order.clone(),env:path.env.clone(),
                                  cache:path.cache.clone(),history:path.history.clone(),
                                  index:writer.count,n:z.len(),actual:c,room:path.history.current
                                });
                            }
                        }
                    }
                    writer.put(row, z, &h, &d, c)?;""",
    )
    src = one(
        src,
        "            for a in 0..r.n {",
        """            for a in 0..r.n {
                if rep==0 && a!=r.actual {continue;}""",
    )
    src = one(
        src,
        "json!([r.index, act, rep, a, r.n]);",
        "json!([r.index, act, rep, a, r.n,r.room]);",
    )
    src = one(src, "let mut budget=remain;", "let mut budget=[0usize;2];")
    src = one(
        src,
        "writer.finish(path.first.is_none(), &force)?;",
        """let mut force=force;
                    force.extend(roots.values().map(|r|r.index));
                    writer.finish(path.first.is_none(), &force)?;""",
    )
    return src


if __name__ == "__main__":
    p = WORK / "examples/horizon48.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "horizon48",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
