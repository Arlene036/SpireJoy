"""Build the research runner with an optional disagreement-conditioned search gain."""

import subprocess

from g39_build import WORK, one
from g101_runner import patch as previous

BIN = WORK / "target/release/examples/roll122"


def patch(source):
    s = previous(source)
    s = one(
        s,
        "assert!(cfg51.len()==8 && cfg51[0]>=0 && cfg51[1]>0);",
        """let mut cfg51=cfg51;
        let gains122=match cfg51.len(){
            8=>[1.0f32,1.0],
            10=>{
                assert_eq!(cfg51[6],35);
                let pair=[cfg51[8] as f32/1e6,cfg51[9] as f32/1e6];
                assert!(pair.iter().all(|v|(0.15..=1.85).contains(v)));
                cfg51.truncate(8);
                pair
            },
            _=>panic!("invalid search configuration")
        };
        assert!(cfg51[0]>=0 && cfg51[1]>0);""",
    )
    s = one(
        s,
        "let best=*sums.iter().max().unwrap();",
        """let best=*sums.iter().max().unwrap();
                        let mut gain122=gains122[0];
                        if gains122[1]!=gain122 {
                            assert_eq!(s.len(),3);
                            let total:i32=(0..sums.len()).map(|j| {
                                s.iter().map(|r|r[j]).max().unwrap()-s.iter().map(|r|r[j]).min().unwrap()
                            }).sum();
                            let spread=total as f32/(108*sums.len()) as f32;
                            assert!((0.0..=1.0).contains(&spread));
                            gain122+=spread*(gains122[1]-gains122[0]);
                        }""",
    )
    return one(s, "*value+=offset.max(-9.);", "*value+=gain122*offset.max(-9.);")


if __name__ == "__main__":
    path = WORK / "examples/roll122.rs"
    path.write_text(patch(path.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll122",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
