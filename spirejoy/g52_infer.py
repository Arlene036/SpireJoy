"""Independent acceptance and conditional rank using the existing option head."""

import subprocess

from g39_build import WORK, one
from g51_infer import patch as parent

BIN = WORK / "target/release/examples/split52"


def patch(src):
    return one(
        parent(src),
        "            super::pick49(_row,z,&x);",
        r"""
            super::pick49(_row,z,&x);
            if std::env::var_os("SPIRE_GATE52").is_some() && offers.len()>1
                && offers.iter().all(|o| matches!(o.0,17|18))
                && offers.iter().filter(|o|o.0==18).count()==1 {
                let peak=offers.iter().zip(z.iter()).filter(|(o,_)|o.0==17)
                    .map(|(_,v)| *v).fold(f32::NEG_INFINITY,f32::max);
                let lse=peak+offers.iter().zip(z.iter()).filter(|(o,_)|o.0==17)
                    .map(|(_,v)|(*v-peak).exp()).sum::<f32>().ln();
                for (o,v) in offers.iter().zip(z.iter_mut()){
                    if o.0==17{*v-=lse;}
                }
            }""",
    )


if __name__ == "__main__":
    p = WORK / "examples/split52.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "split52",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
