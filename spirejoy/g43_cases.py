"""Audit eligible selections, marked instances and draws in held-out runs only."""

import json
import os
import subprocess
from pathlib import Path

from g26_eval import STREAM, encode
from g29_usage import name, vocab
from g39_build import WORK, one
from g39_play import collect
from g43_design import POLICIES
from g43_eval import lock, read
from v8_collect import digest

EXAMPLE = "cases43"
EXE = WORK / "target/release/examples" / EXAMPLE


def build():
    src = (WORK / "examples/scratch39.rs").read_text()
    needle = "                    if probe && row.is_combat {"
    patch = """
                    let mut c=c;
                    if d.dtype == dt::COMBAT_CHOICE {
                        if let Some(i)=path.history.current {
                            let n=path.history.fights.get(&i).unwrap()["events"].as_array().unwrap().len();
                            let hand:Vec<u32>=path.env.rm().combat.as_ref().unwrap().player.hand.iter().map(|x|x.get()).collect();
                            if let Ok(force)=std::env::var("SPIRE_OVERRIDE") {
                                let parts:Vec<usize>=force.split(',').map(|s|s.parse().unwrap()).collect();
                                if i as usize==parts[0] && n==parts[1] {
                                    assert!(parts[2]<d.members.len());
                                    c=parts[2];
                                }
                            }
                            let width=self.combat.header().layout.n_cont;
                            let column=sts2_e2e::schema::sc("SLY");
                            let mut probe=row.clone();
                            let sly:Vec<u16>=row.cls_tok.iter().map(|&j| {
                                let k=j as usize*width+column;
                                probe.cont[k]=0;
                                row.cont[k]
                            }).collect();
                            let control=self.combat.forward_row(&probe).unwrap().0;
                            eprintln!("{}",json!([i,n,hand,z,c,d.members,sly,control]));
                        }
                    }
"""
    (WORK / f"examples/{EXAMPLE}.rs").write_text(one(src, needle, patch + needle))
    subprocess.run(
        [
            "cargo",
            "+1.99.1",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--example",
            EXAMPLE,
            "-j",
            "3",
        ],
        cwd=WORK,
        check=True,
    )


def replay(k, s, choice=None):
    p = POLICIES[k]
    env = dict(
        {a: b for a, b in os.environ.items() if not a.startswith("SPIRE_")},
        SPIRE_STREAM=str(STREAM),
        SPIRE_RELATION=str(p / "edges.json"),
        VECLIB_MAXIMUM_THREADS="1",
    )
    if choice is not None:
        env["SPIRE_OVERRIDE"] = ",".join(map(str, choice))
    proc = subprocess.run(
        [EXE, p / "build.e2ew", p / "combat.e2ew", "Silent", str(s), "cal", "-"],
        env=env,
        capture_output=True,
        check=True,
    )
    game = json.loads(proc.stdout)
    if choice is None and game != collect(p, "Silent", s, STREAM)[1]:
        raise ValueError("trace divergence")
    return game, list(map(json.loads, proc.stderr.splitlines()))


def summarize(k, s, ref):
    from math import exp

    from joyrm.settled30 import evaluate

    g, decisions = replay(k, s)
    if g["picks"] != ref["picks"] or g["floor"] != ref["floor"]:
        raise ValueError("changed decisions")
    picks = [
        {
            "floor": m[1],
            "choice": name(vocab()[m[2][m[3]][1]][1])
            if m[2][m[3]][0] == 17
            else "skip",
            "offsets": m2[2],
        }
        for m, m2 in zip(g["picks"], g["kg"], strict=True)
    ]
    cases = []
    for key, b in g["bosses"].items():
        seq = [x for _, x in b["events"]]
        switches = [
            i
            for i, (_, _, _, e) in enumerate(seq)
            if e[:2] == ["power", "MasterPlanner"] and e[3]
        ]
        if not switches:
            continue
        active = switches[0]
        added = set()
        targets = {}
        for i, (_, _, _, e) in enumerate(seq):
            if e[:2] == ["flash", "MasterPlanner"] and i + 1 < len(seq):
                added.update(set(b["observed"][i + 1][1]) - set(b["observed"][i][1]))
            if e[0] == "discard" and i > active:
                targets[i] = sorted(added.intersection(b["observed"][i][1]))
        audit = {
            "fight": int(key),
            "install_turn": seq[active][0],
            "discards_before": sum(x[3][0] == "discard" for x in seq[:active]),
            "discards_after": len(targets),
            "marked_instances": len(added),
            "decisions": [],
        }
        for f, n, hand, logits, selected, members, flags, control in decisions:
            if f != int(key) or n not in targets:
                continue
            overlap = sorted(set(hand) & set(targets[n]))
            row = {
                "offset": n,
                "turn": seq[n][0],
                "marked_in_hand": overlap,
                "choice": selected,
                "legal": len(logits),
            }
            audit["decisions"].append(row)
            if not overlap:
                continue
            if any(len(m) != 1 for m in members) or len(logits) != len(hand):
                raise ValueError("merged or partial choice")
            w = [exp(z - max(logits)) for z in logits]
            ctrl = [exp(z - max(control)) for z in control]
            trials = row["all_options"] = []
            for j in range(len(logits)):
                new, _ = replay(k, s, (f, n, j))
                fight = new["bosses"][key]
                events = [x for _, x in fight["events"]]
                if events[:n] != seq[:n] or (j == selected and new != g):
                    raise ValueError("diverging factual replay")
                e = events[n][3]
                if e[0] != "discard" or e[1] not in hand:
                    raise ValueError("missing discard")
                same_turn = [x for t, _, _, x in events[n:] if t == seq[n][0]]
                trials.append(
                    {
                        "uid": e[1],
                        "card": e[2],
                        "marked": e[1] in overlap,
                        "p": w[j] / sum(w),
                        "candidate_sly": bool(flags[j]),
                        "p_without_action_sly": ctrl[j] / sum(ctrl),
                        "immediate_auto": same_turn[1][:4]
                        == ["play", e[1], e[2], True],
                        "later_plays": [x[1:4] for x in same_turn if x[0] == "play"],
                        "spend": sum(x[1] for x in same_turn if x[0] == "spend"),
                        "block": sum(x[1] for x in same_turn if x[0] == "block"),
                        "clear": fight["cleared"],
                        "floor": new["floor"],
                        "joy": evaluate(new, full=True)["joy"],
                    }
                )
            if sorted(x["uid"] for x in trials) != sorted(hand):
                raise ValueError("incomplete discard sweep")
        cases.append(audit)
    return {
        "seed": s,
        "floor": g["floor"],
        "deck": len(g["deck"]),
        "choices": picks,
        "observed": ref["cards43"],
        "fights": cases,
    }


def run():
    data = {"code": digest(Path(__file__)), "runner": digest(EXE)}
    for key in ("combine43", "strict43"):
        records = read(key)["Silent"]
        data[key] = {
            "meta": lock(key),
            "cases": [
                summarize(key, r["opening"], r)
                for r in records
                if any(
                    d["repeated_payoff"] or d.get("marks_events")
                    for d in r["cards43"].values()
                )
            ],
        }
        Path(f"runs/g43/{key}-examples.json").write_text(encode(data[key]) + "\n")
        for record in data[key]["cases"]:
            for field in ("seed", "deck", "choices"):
                del record[field]
    Path("results/graph43-cases.json").write_text(encode(data) + "\n")


if __name__ == "__main__":
    build()
    run()
