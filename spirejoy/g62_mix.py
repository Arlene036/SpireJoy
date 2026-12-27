"""Replay a self-play prefix, then collect only fresh on-policy actions and forks."""

import subprocess

from g39_build import WORK, one
from g60_mix import patch as original

BIN = WORK / "target/release/examples/restart62"


def patch(src):
    src = one(
        original(src),
        "let mut trace=vec![];",
        r"""
        let mut trace=vec![];
        let prefix62:Vec<(u8,usize,usize)>=if path.first.is_none(){
            std::env::var("SPIRE_PREFIX62").map_or_else(|_|vec![],|s|serde_json::from_str(&s).unwrap())
        }else{vec![]};
    """,
    )
    src = one(
        src,
        'result["gates54"]=json!(gates54);',
        r"""
                    assert!(writer.count>=prefix62.len());
                    result["restart62"]=json!(prefix62.len());
                    result["gates54"]=json!(gates54);
    """,
    )
    marker = "                    let (row, mut z, h) = self.policy(&d, &path.env, &mut path.cache);"
    return one(
        src,
        marker,
        r"""
                    // The saved prefix already took these legal actions. Keep
                    // replay history, caches, prior order and absolute step IDs.
                    // Never put forced rows in the learner or root reservoir.
                    if let Some(&(kind62,a62,n62))=prefix62.get(writer.count){
                        assert_eq!((d.dtype,d.members.len()),(kind62,n62));
                        let row:PolicyRow=encode_for(&self.build,&d,path.env.rm(),&mut path.cache).unwrap().into();
                        if !row.is_combat || d.dtype==dt::CARD_REWARD{
                            kg.observe(path.env.rm().run_state.master_deck.iter()
                                 .map(|x|(x.uid.get(),x.card_id.to_python_name().to_string())).collect());
                        }
                        assert!(a62<n62);
                        if trace54{trace.push(json!([kind62,a62,n62]));}
                        writer.count+=1;
                        step=path.history.advance(&mut path.env,Some(a62));
                        continue;
                    }
"""
        + marker,
    )


if __name__ == "__main__":
    f = WORK / "examples/restart62.rs"
    f.write_text(patch(f.with_name("scratch39.rs").read_text()))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "restart62",
            "--locked",
            "--offline",
            "-j",
            "4",
        ],
        cwd=WORK,
        check=True,
    )
