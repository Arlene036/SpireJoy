"""Cross the source of play probability mass with the source of play rankings."""

import subprocess

from g39_build import WORK, one
from g91_mix import configure as previous
from g91_mix import patch as build

BIN = WORK / "target/release/examples/roll92"


def configure(cmd, env, mode):
    previous(cmd, env, "none" if mode == "none" else "long")
    cmd[0] = BIN
    if mode in ("rank", "family"):
        fields = env["SPIRE_BLIND51"].split(",")
        if fields[6:] != ["35", "4"]:
            raise ValueError("unexpected horizon")
        fields[6] = "39" if mode == "rank" else "40"
        env["SPIRE_BLIND51"] = ",".join(fields)
    elif mode not in ("long", "none"):
        raise ValueError(mode)


def patch(s):
    s = build(s)
    s = one(
        s,
        "let (_,s)=probe51(&path.env,&d,&z,writer.count,&cfg51,check51);",
        """let split92=matches!(cfg51[6],39|40);
                        let mut probe92=cfg51.clone();
                        if split92 {probe92[6]=35;}
                        let (_,s)=probe51(&path.env,&d,&z,writer.count,&probe92,check51);
                        let raw92=if split92 {z.clone()}else{Vec::new()};""",
    )
    return one(
        s,
        "probes51.push(json!([writer.count,v.fight,v.turn,d.dtype,d.act,s,null,null]));",
        """if split92 {
                            let group:Vec<usize>=row.cls_kind.iter().enumerate()
                                .filter_map(|(i,&k)| matches!(k,1|2).then_some(i)).collect();
                            let shift=if group.is_empty(){0.}else{logsum47(&z,&group)-logsum47(&raw92,&group)};
                            for (i,value) in z.iter_mut().enumerate() {
                                let play=matches!(row.cls_kind[i],1|2);
                                if cfg51[6]==39 {
                                    *value=if play{*value-shift}else{raw92[i]};
                                } else if play {
                                    *value=raw92[i]+shift;
                                }
                            }
                        }
                        probes51.push(json!([writer.count,v.fight,v.turn,d.dtype,d.act,s,null,null]));""",
    )


if __name__ == "__main__":
    p = WORK / "examples/roll92.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "roll92",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
