//! Reproduce one archived greedy trajectory with extra public-state diagnostics.
use serde_json::{json, Value};
use sts2_e2e::{
    contracts::dt,
    env::*,
    net::{E2eNet, PolicyRow},
    tokens::{encode_for, TokCache},
};
fn main() {
    let input: Value = serde_json::from_reader(std::io::stdin()).unwrap();
    let net = E2eNet::from_bytes(&std::fs::read("net.e2ew").unwrap()).unwrap();
    let role = parse_character_for(input["role"].as_str().unwrap(), net.build().unwrap()).unwrap();
    let seed = input["seed"].as_i64().unwrap();
    let mut env = E2eEnv::over_run(
        new_run_from_game_seed_for(&seed.to_string(), role, 10).unwrap(),
        seed,
    );
    let mut cache = TokCache::new();
    let mut step = env.reset();
    let mut j = 0usize;
    let mut t = 0usize;
    let mut log_at = (usize::MAX, 0usize);
    let mut interventions = input["combat"].as_array().into_iter().flatten().peekable();
    while let Step::Decision(d) = step {
        let row: PolicyRow = encode_for(&net, &d, env.rm(), &mut cache).unwrap().into();
        let mut c = net.act_greedy(&row);
        if d.ooc.is_some()
            && matches!(
                d.dtype,
                dt::CARD_REWARD
                    | dt::SHOP
                    | dt::SMITH
                    | dt::CARD_REMOVE
                    | dt::CARD_UPGRADE
                    | dt::RELIC_REWARD
                    | dt::BOSS_RELIC
            )
        {
            let p = &input["path"][j];
            assert_eq!(p["teacher"], c);
            assert_eq!(p["floor"], d.floor);
            c = p["selected"].as_u64().unwrap() as usize;
            j += 1;
        }
        if let Some(v) = &d.combat {
            if interventions.peek().is_some_and(|e| e["n"] == t) {
                let e = interventions.next().unwrap();
                assert_eq!(e["teacher"], c);
                c = e["selected"].as_u64().unwrap() as usize;
            }
            let a = &d.obs_actions[d.members[c][0]];
            let s = &v.snap;
            let r = &input["trace"][t];
            assert_eq!(r[6], a["action"]);
            assert_eq!(r[2], v.turn);
            assert_eq!(r[7], s["player"]["hp"]);
            if let Some(idx) = a["card_index"].as_u64() {
                assert_eq!(s["hand"][idx as usize]["id"], r[4]);
            }
            if input["inspect_events"] == true {
                let cs = env.rm().combat.as_ref().unwrap();
                let log = cs.combat_log.event_log.rows();
                if log_at.0 != v.fight {
                    log_at = (v.fight, 0);
                }
                let events: Vec<_> = log[log_at.1..]
                    .iter()
                    .filter_map(|e| {
                        let line = format!("{:?}", e.entry);
                        (line.starts_with("CardPlayStarted") || line.starts_with("CardDiscarded"))
                            .then_some(line)
                    })
                    .collect();
                log_at.1 = log.len();
                let granted: Vec<_> = cs
                    .player
                    .hand
                    .iter()
                    .enumerate()
                    .filter(|(_, uid)| cs.player.sly_this_combat.contains(uid))
                    .map(|(i, _)| s["hand"][i]["id"].clone())
                    .collect();
                println!(
                    "{}",
                    json!({"events": events,"granted":granted,"n":cs.player.sly_this_combat.len(),"gap":null,"changed":false})
                );
            }
            if input["inspect_discards"] == true
                && matches!(
                    s["choice"]["kind"].as_str(),
                    Some("discard_from_hand" | "discard_from_hand_and_draw")
                )
            {
                let player = &env.rm().combat.as_ref().unwrap().player;
                let hand: Vec<_> = player.hand.iter().enumerate().map(|(i, uid)| {
                    json!({"name":s["hand"][i]["id"],"granted":player.sly_this_combat.contains(uid)})
                }).collect();
                let selections: Vec<Vec<usize>> = d
                    .members
                    .iter()
                    .map(|group| {
                        d.obs_actions[group[0]]["selection"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|idx| {
                                let opt = &s["choice"]["options"][idx.as_u64().unwrap() as usize];
                                let pos = opt["hand_index"].as_u64().unwrap() as usize;
                                assert_eq!(opt["id"], hand[pos]["name"]);
                                pos
                            })
                            .collect()
                    })
                    .collect();
                println!(
                    "{}",
                    json!({"discard_row": t, "hand":hand, "choices":selections,"selected":c})
                );
            }
            if input["inspect_hand"] == true {
                let h = &env.rm().combat.as_ref().unwrap().player.hand;
                let cards: Vec<_> = h
                    .iter()
                    .enumerate()
                    .map(|(i, u)| json!([format!("{u:?}"), s["hand"][i]["id"]]))
                    .collect();
                println!("{}", json!({"at":t,"cards":cards,"play":a["card_index"]}));
            }
            if a["action"] == "end_turn" {
                let playable: Vec<_> = d
                    .members
                    .iter()
                    .filter_map(|g| {
                        let b = &d.obs_actions[g[0]];
                        if b["action"] != "play" {
                            return None;
                        }
                        let card = &s["hand"][b["card_index"].as_u64()? as usize];
                        Some(json!([card["id"], card["cost"]]))
                    })
                    .collect();
                println!(
                    "{}",
                    json!({"row":t,"floor":d.floor,"energy":s["player"]["energy"],"playable":playable})
                );
            } else if t == 0 || input["trace"][t - 1][2] != r[2] || input["trace"][t - 1][0] != r[0]
            {
                println!(
                    "{}",
                    json!({"row":t,"floor":d.floor,"start":s["player"]["energy"]})
                );
            }
            t += 1;
        } else {
            let deck: Vec<_> = env
                .rm()
                .run_state
                .master_deck
                .iter()
                .map(|x| (format!("{:?}", x.card_id), x.upgraded))
                .collect();
            println!(
                "{}",
                json!({"floor":d.floor,"event":d.event_name,"choice":d.actions[d.members[c][0]],"deck":deck})
            );
        }
        step = env.step(c);
    }
    assert!(interventions.next().is_none());
    assert_eq!(input["trace"].as_array().unwrap().len(), t);
    assert_eq!(input["path"].as_array().unwrap().len(), j);
}
