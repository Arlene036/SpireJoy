//! Collect one-step siblings for auxiliary pretraining. The actual actor is frozen.
use serde_json::{json, Value};
use std::io::{self, Write};
use sts2_e2e::{
    env::{new_run_from_game_seed_for, parse_character_for, E2eEnv, Step},
    net::{E2eNet, PolicyRow},
    tokens::{encode_for, TokCache},
};

fn totals(s: &Value) -> [i64; 8] {
    let p = &s["player"];
    let hand = s["hand"].as_array().unwrap();
    let pile = |k: &str| -> i64 {
        s[k].as_array()
            .unwrap()
            .iter()
            .map(|r| r[1].as_i64().unwrap())
            .sum()
    };
    [
        p["block"].as_i64().unwrap(),
        p["energy"].as_i64().unwrap(),
        p["hp"].as_i64().unwrap(),
        hand.len() as i64,
        hand.iter().filter(|c| c["id"] == "SHIV").count() as i64,
        pile("exhaust"),
        s["enemies"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| e["hp"].as_i64().unwrap().max(0))
            .sum(),
        pile("discard"),
    ]
}

fn main() {
    let mut args = std::env::args().skip(1);
    let net = E2eNet::from_bytes(&std::fs::read("net.e2ew").unwrap()).unwrap();
    let role = args.next().unwrap();
    let seed = args.next().unwrap();
    let c = parse_character_for(&role, net.build().unwrap()).unwrap();
    let mut env = E2eEnv::over_run(
        new_run_from_game_seed_for(&seed, c, 10).unwrap(),
        seed.parse().unwrap(),
    );
    let mut cache = TokCache::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut step = env.reset();
    while let Step::Decision(d) = step {
        let row: PolicyRow = encode_for(&net, &d, env.rm(), &mut cache).unwrap().into();
        let choice = net.act_greedy(&row);
        if let Some(v) = &d.combat {
            let s = &v.snap;
            let mut branches = Vec::new();
            for (j, group) in d.members.iter().enumerate() {
                let a = &d.obs_actions[group[0]];
                if a["action"] != "play" {
                    continue;
                }
                let card = &s["hand"][a["card_index"].as_u64().unwrap() as usize];
                // Same run and RNG snapshot for every legal play. Never feed the successor to the actor.
                let mut sibling = env.clone();
                let mut next = sibling.step(j);
                let mut subchoices = 0;
                let after = loop {
                    let Step::Decision(n) = next else { break None };
                    let Some(w) = &n.combat else { break None };
                    if w.fight != v.fight || w.turn != v.turn {
                        break None;
                    }
                    if w.snap["choice"].is_null() {
                        break Some(totals(&w.snap));
                    }
                    // Resolve only pending choices, never play another ordinary card.
                    if subchoices == 16 || n.obs_actions.iter().any(|a| a["action"] == "play") {
                        break None;
                    }
                    let policy: PolicyRow =
                        encode_for(&net, &n, sibling.rm(), &mut TokCache::new())
                            .unwrap()
                            .into();
                    next = sibling.step(net.act_greedy(&policy));
                    subchoices += 1;
                };
                let id = row.cat[row.cls_tok[j] as usize * net.header().layout.n_cat
                    + net.header().layout.main_col];
                branches.push(json!({"id":id,"card":card["id"],"up":card["upgraded"],"cost":card["cost"],"target":a["target_index"],"played":choice==j,"after":after,"subchoices":subchoices}));
            }
            if !branches.is_empty() {
                writeln!(out,"{}",json!({"row":d.row,"fight":v.fight,"turn":v.turn,"before":totals(s),"plays":branches})).unwrap();
            }
        }
        step = env.step(choice);
    }
    let Step::Terminal(t) = step else {
        unreachable!()
    };
    assert!(matches!(t.outcome, "won" | "lost"));
    writeln!(
        out,
        "{}",
        json!({"outcome":t.outcome,"seed":seed,"role":role})
    )
    .unwrap();
}
