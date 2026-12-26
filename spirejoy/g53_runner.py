"""Build scoped swaps and all-action noncombat forks in the local experiment runner."""

import subprocess

from g39_build import WORK, one
from g52_infer import patch as parent

BIN = WORK / "target/release/examples/routes53"
GROUPS = {
    "map": (9,),
    "camp": (15, 16),
    "shop": (14,),
    "event": (17,),
    "opening": (8,),
    "other": (11, 12, 13, 18, 19, 20, 21, 22, 23, 24, 40, 41),
}


def patch(src):
    s = parent(src)
    s = one(
        s,
        "        let mut z=z;",
        """        let mut z=z;
        thread_local!{
            static SWAP53:Option<(Vec<u8>,E2eNet)>=std::env::var_os("SPIRE_NAV53").map(|path|{
                let kinds=std::env::var("SPIRE_KIND53").unwrap().split(',').map(|v|v.parse::<u8>().unwrap()).collect();
                (kinds,E2eNet::from_bytes(&std::fs::read(path).unwrap()).unwrap())
            });
        }
        if !row.is_combat && d.dtype!=dt::CARD_REWARD {
            SWAP53.with(|source|{
                if let Some((kinds,actor))=source {
                    if kinds.contains(&d.dtype){z=actor.forward_row(&row).unwrap().0;}
                }
            });
        }""",
    )
    s = one(
        s,
        "        let mut seen = 0u64;",
        """        let mut seen = 0u64;
        let types53:Vec<u8>=std::env::var("SPIRE_FORK53").unwrap_or_else(|_|"10".into()).split(',').map(|v|v.parse::<u8>().unwrap()).collect();""",
    )
    s = one(
        s,
        """                    if d.dtype == dt::CARD_REWARD {
                        let i = usize::from(d.act) - 1;
                        visits[i] += 1;""",
        """                    if types53.contains(&d.dtype) && z.len()>1 && path.first.is_none(){
                        let i = usize::from(d.act) - 1;
                        visits[i] += 1;""",
    )
    s = one(
        s,
        "                        let l = &self.build.header().layout;\n                        let offers: Vec<_> = row\n                            .cls_tok\n                            .iter()\n                            .zip(&row.cls_kind)\n                            .map(|(&i, &k)| (k, row.cat[i as usize * l.n_cat + l.main_col]))\n                            .collect();\n                        assert!(path.history.current.is_none());",
        """                    }
                    if d.dtype==dt::CARD_REWARD {
                        let l=&self.build.header().layout;
                        let offers:Vec<_>=row.cls_tok.iter().zip(&row.cls_kind)
                            .map(|(&i,&k)|(k,row.cat[i as usize*l.n_cat+l.main_col])).collect();
                        assert!(path.history.current.is_none());""",
    )
    s = one(
        s,
        "            for a in 0..r.n {",
        """            for a in 0..r.n {
                // The masked combat planner derives its seed from the decision
                // index. Restart every arm just after the forced decision.
                writer.count = r.index+1;""",
    )
    return one(
        s,
        '        "sweep" => 0..3,',
        '        "sweep" => 0..std::env::var("SPIRE_REPS53").map_or(3,|s|s.parse::<usize>().unwrap()),',
    )


if __name__ == "__main__":
    p = WORK / "examples/routes53.rs"
    p.write_text(patch(p.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "routes53",
            "--offline",
            "--locked",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
