"""Build the isolated research runner with an opt-in normalized copy feature."""

import subprocess

from g39_build import WORK, one
from g92_mix import patch as generate

BIN = WORK / "target/release/examples/roll98"


def patch(s):
    return one(
        generate(s),
        "let row: PolicyRow = encode_for(&self.build, d, env.rm(), cache).unwrap().into();",
        """let mut row: PolicyRow = encode_for(&self.build, d, env.rm(), cache).unwrap().into();
        // Use the same public, normalized deck IDs the network sees.
        if !row.is_combat && d.dtype==dt::CARD_REWARD &&
            std::env::var("SPIRE_COPIES98").as_deref()==Ok("1") {
            let layout=&self.build.header().layout;
            assert_eq!((layout.n_cat,layout.main_col,layout.n_cont),(32,17,210));
            for (&i,&kind) in row.cls_tok.iter().zip(&row.cls_kind) {
                if kind!=17 {continue;}
                let tok=i as usize;
                if row.sec[tok]!=32 {continue;}
                let id=row.cat[tok*32+17];
                // The low reserved IDs represent null or unknown entities.
                if id<=11 {continue;}
                let mut n=0.;
                for j in 0..row.pool_tok.len(){
                    if row.sec[row.pool_tok[j] as usize]==27 && row.pool_vid[j]==id as u16 {
                        n+=sts2_e2e::net::f16_to_f32(row.pool_w[j]);
                    }
                }
                row.cont[tok*210+169]=sts2_e2e::net::f32_to_f16(n/5.);
            }
        }""",
    )


if __name__ == "__main__":
    path = WORK / "examples/roll98.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll98",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
