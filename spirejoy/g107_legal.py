"""Evaluation-only observer of discard opportunities. Training never loads this executable."""

import subprocess

from g39_build import WORK, one
from g107_runner import patch

OBSERVER = WORK / "target/release/examples/observe107"
LOG = """
                    if mode=="sweep" && row.is_combat {
                        if let (Some(i), Some(st)) = (path.history.current,path.env.rm().combat.as_ref()){
                            let b=path.history.fights.get_mut(&i).unwrap();
                            let n=b["events"].as_array().unwrap().len();
                            let hand:Vec<_>=st.player.hand.iter().map(|u|u.get()).collect();
                            let targets:Vec<_>=st.pending_choice.as_ref().filter(|x|matches!(x.kind,
                                sts2_core::ChoiceKind::DiscardFromHand | sts2_core::ChoiceKind::DiscardFromHandAndDraw))
                                .into_iter().flat_map(|x|x.options.iter()).filter_map(|x|x.card_uid.map(|u|u.0.get())).collect();
                            let plays:Vec<_>=row.cls_tok.iter().zip(&row.cls_kind).enumerate().filter_map(|(j,(&p,&kind))|{
                                if d.dtype!=1 || !matches!(kind,1|2) {return None;}
                                let cid=row.cat[p as usize*self.build.header().layout.n_cat+17];
                                Some((cid,d.actions[d.members[j][0]]["card_index"].as_u64().map(|k| hand[k as usize]).expect("missing play slot")))
                            }).collect();
                            if b.get("legal107").is_none(){b["legal107"]=json!([]);}
                            b["legal107"].as_array_mut().unwrap().push(json!([n,hand,targets,plays]));
                        }
                    }
"""

if __name__ == "__main__":
    marker = "                    // Emit diagnostics after sampling."
    src = patch((WORK / "examples/scratch39.rs").read_text())
    (WORK / "examples/observe107.rs").write_text(one(src, marker, LOG + marker))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--release",
            "--example",
            "observe107",
            "--locked",
            "--offline",
            "-j",
            "2",
        ],
        cwd=WORK,
        check=True,
    )
