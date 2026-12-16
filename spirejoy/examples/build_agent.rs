//! Public observations for a residual policy. Keep hidden state inside the simulator.
use serde_json::{json, Value};
use std::io::{self, Write};
use sts2_e2e::{
    contracts::dt,
    env::*,
    net::{argmax, f16_to_f32, E2eNet, PolicyRow},
    tokens::{encode_for, TokCache},
};
fn read() -> String {
    let mut s = String::new();
    if io::stdin().read_line(&mut s).unwrap() == 0 {
        std::process::exit(0);
    }
    s.trim().to_owned()
}
fn send(v: Value) {
    println!("{v}");
    io::stdout().flush().unwrap()
}
fn main() {
    let net = E2eNet::from_bytes(&std::fs::read("net.e2ew").unwrap()).unwrap();
    // A separate research mode. No change to the normal actor or replay protocol.
    let mut params = std::env::args().skip(1);
    let mut probe = params.next();
    let observe = probe.as_deref() == Some("--observe");
    if observe {
        probe = None;
        assert!(sts2_core::event_log::forced_by_env());
    }
    // A learned combat adapter may propose a legal play. The teacher still picks targets.
    let joint = if probe.as_deref() == Some("--joint") {
        probe = None;
        params
            .next()
            .unwrap()
            .split(',')
            .map(str::to_owned)
            .collect::<Vec<_>>()
    } else {
        vec![]
    };
    let margin: f32 = params.next().map_or(0.0, |v| v.parse().unwrap());
    let discard_bias: f32 = params.next().map_or(0.0, |v| v.parse().unwrap());
    let suppress_floor: Option<i32> = params.next().map(|v| v.parse().unwrap());
    let layout = &net.header().layout;
    loop {
        let request = read();
        if request == "quit" {
            break;
        }
        let mut p = request.split_whitespace();
        let role = p.next().unwrap();
        let character = parse_character_for(role, net.build().unwrap()).unwrap();
        let seed = p.next().unwrap();
        let noisy = p.next() == Some("soft");
        let mut env = E2eEnv::over_run(
            new_run_from_game_seed_for(seed, character, 10).unwrap(),
            seed.parse().unwrap(),
        );
        let mut cache = TokCache::new();
        let mut step = env.reset();
        let mut trace = vec![];
        let mut evidence = vec![];
        let mut log_at = (usize::MAX, 0usize);
        let mut branch = None;
        let mut last = 0;
        let mut mistakes = 0;
        loop {
            match step {
                Step::Terminal(t) => {
                    let rs = &env.rm().run_state;
                    let deck: Vec<_> = rs
                        .master_deck
                        .iter()
                        .map(|x| (format!("{:?}", x.card_id), x.upgraded))
                        .collect();
                    let mut terminal = json!({"outcome":t.outcome,"floor":t.floor,"error":t.error,"trace":trace,"deck":deck,"mistakes":mistakes});
                    if probe.is_some() {
                        terminal["evidence"] = json!(evidence);
                    }
                    if observe {
                        terminal["events"] = json!(evidence);
                    }
                    send(terminal);
                    let reply = read();
                    if reply == "done" {
                        break;
                    }
                    let (e, k, n, m): &(E2eEnv, TokCache, usize, usize) = branch.as_ref().unwrap();
                    env = e.clone();
                    cache = k.clone();
                    trace.truncate(*n);
                    if observe {
                        evidence.truncate(*n);
                        log_at = (usize::MAX, 0);
                    }
                    last = *n;
                    mistakes = *m;
                    step = env.step(reply.parse().unwrap());
                }
                Step::Decision(d) => {
                    let row: PolicyRow = encode_for(&net, &d, env.rm(), &mut cache).unwrap().into();
                    let logits = net.logits(&row);
                    let mut c = argmax(&logits);
                    if let Some(o) = &d.ooc {
                        if matches!(
                            d.dtype,
                            dt::CARD_REWARD
                                | dt::SHOP
                                | dt::SMITH
                                | dt::CARD_REMOVE
                                | dt::CARD_UPGRADE
                                | dt::RELIC_REWARD
                                | dt::BOSS_RELIC
                        ) {
                            let actions: Vec<_> =
                                d.members.iter().map(|m| &d.actions[m[0]]).collect();
                            let mut tokens = Vec::new();
                            for (i, sec) in row.sec.iter().enumerate() {
                                if row.tok_flags[i] & layout.tf_hidden != 0 {
                                    continue;
                                }
                                let cats = &row.cat[i * layout.n_cat..(i + 1) * layout.n_cat];
                                let cont: Vec<_> = row.cont
                                    [i * layout.n_cont..(i + 1) * layout.n_cont]
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, v)| **v != 0)
                                    .map(|(j, &v)| (j, f16_to_f32(v)))
                                    .collect();
                                tokens.push((
                                    i,
                                    sec,
                                    cats[layout.main_col],
                                    cats[1],
                                    &cats[18..21],
                                    cont,
                                ));
                            }
                            let rs = &env.rm().run_state;
                            send(
                                json!({"type":d.dtype,"act":d.act,"floor":d.floor,"row":d.row,"tokens":tokens,"indices":row.cls_tok,"kinds":row.cls_kind,"actions":actions,"cards":o.run_obs["card_reward_option_ids"],"deck":o.run_obs["deck"],"hp":rs.current_hp,"max_hp":rs.max_hp,"gold":rs.gold,"logits":logits,"teacher":c,"history":&trace[last..]}),
                            );
                            last = trace.len();
                            let r = read();
                            if let Some(a) = r.strip_prefix("save ") {
                                assert!(branch.is_none());
                                branch = Some((env.clone(), cache.clone(), trace.len(), mistakes));
                                c = a.parse().unwrap();
                            } else {
                                c = r.parse().unwrap();
                            }
                        }
                    }
                    if let Some(v) = &d.combat {
                        let s = &v.snap;
                        if noisy
                            && d.dtype == dt::COMBAT_TURN
                            && (d.row as u64 * 2654435761 % 100) < 12
                        {
                            if let Some((j, _)) = logits
                                .iter()
                                .enumerate()
                                .filter(|(j, x)| *j != c && logits[c] - **x <= 1.5)
                                .max_by(|a, b| a.1.total_cmp(b.1))
                            {
                                c = j;
                                mistakes += 1;
                            }
                        }
                        if !joint.is_empty() && d.dtype == dt::COMBAT_TURN {
                            let mut choices = Vec::new();
                            for (i, group) in d.members.iter().enumerate() {
                                let a = &d.obs_actions[group[0]];
                                if a["action"] != "play" {
                                    continue;
                                }
                                let card = &s["hand"][a["card_index"].as_u64().unwrap() as usize];
                                if joint.iter().any(|k| card["id"] == *k) {
                                    choices.push((i, &card["id"], logits[c] - logits[i]));
                                }
                            }
                            if !choices.is_empty() {
                                send(
                                    json!({"combat":true,"n":trace.len(),"floor":d.floor,"act":d.act,"room":v.room,"turn":v.turn,"energy":s["player"]["energy"],"hp":s["player"]["hp"],"options":choices,"teacher":c,"hand":s["hand"].as_array().unwrap().iter().map(|card|&card["id"]).collect::<Vec<_>>() }),
                                );
                                let chosen: usize = read().parse().unwrap();
                                assert!(
                                    c == chosen || choices.iter().any(|(i, _, _)| *i == chosen)
                                );
                                c = chosen;
                            }
                        }
                        if observe {
                            use sts2_core::event_log::EventLogEntry::*;
                            let cs = env.rm().combat.as_ref().unwrap();
                            let log = cs.combat_log.event_log.rows();
                            if log_at.0 != v.fight {
                                log_at = (v.fight, 0);
                            }
                            let mut drawn = 0;
                            let mut exhausted = 0;
                            let mut discards = Vec::new();
                            let mut linked = 0;
                            let mut flashes = 0;
                            for row in &log[log_at.1..] {
                                match row.entry {
                                    CardDrawn {
                                        from_hand_draw: false,
                                        ..
                                    } => drawn += 1,
                                    CardExhausted { .. } => exhausted += 1,
                                    CardDiscarded { card, upgraded } => {
                                        discards.push((card, upgraded))
                                    }
                                    CardPlayStarted {
                                        card,
                                        upgraded,
                                        auto_played: true,
                                        ..
                                    } => {
                                        if let Some(k) =
                                            discards.iter().position(|x| *x == (card, upgraded))
                                        {
                                            linked += 1;
                                            discards.swap_remove(k);
                                        }
                                    }
                                    PowerFlashed {
                                        creature: sts2_core::event_log::LogCreature::Player(_),
                                        ..
                                    } => flashes += 1,
                                    _ => {}
                                }
                            }
                            log_at.1 = log.len();
                            // Slots, not names. Two same-name cards can have different keywords.
                            let mut offered = false;
                            let mut taken = false;
                            let menu = matches!(
                                s["choice"]["kind"].as_str(),
                                Some("discard_from_hand" | "discard_from_hand_and_draw")
                            );
                            if menu {
                                for (i, group) in d.members.iter().enumerate() {
                                    let act = &d.obs_actions[group[0]];
                                    let Some(indices) = act["selection"].as_array() else {
                                        continue;
                                    };
                                    let hit = indices.iter().any(|index| {
                                        let opt = &s["choice"]["options"]
                                            [index.as_u64().unwrap() as usize];
                                        let Some(n) =
                                            opt["hand_index"].as_u64().map(|x| x as usize)
                                        else {
                                            return false;
                                        };
                                        cs.player.hand.get(n).is_some_and(|uid| {
                                            opt["id"] == s["hand"][n]["id"]
                                                && sts2_core::card_effects::card_is_sly(cs, *uid)
                                        })
                                    });
                                    offered |= hit;
                                    taken |= hit && i == c;
                                }
                            }
                            evidence.push(json!({
                                "menu":menu, "offered":offered, "taken":taken,
                                "draw":drawn, "exhaust":exhausted, "discard":discards.len()+linked,
                                "linked":linked,"flash":flashes,"energy":s["player"]["energy"]
                            }));
                        }
                        if let Some(focus) = &probe {
                            let cs = env.rm().combat.as_ref().unwrap();
                            let log = cs.combat_log.event_log.rows();
                            if log_at.0 != v.fight {
                                log_at = (v.fight, 0);
                            }
                            let events: Vec<_> = log[log_at.1..]
                                .iter()
                                .filter_map(|e| {
                                    let line = format!("{:?}", e.entry);
                                    (line.starts_with("CardPlayStarted")
                                        || line.starts_with("CardDiscarded"))
                                    .then_some(line)
                                })
                                .collect();
                            log_at.1 = log.len();
                            let mut gap = None;
                            let mut changed = false;
                            for (i, m) in d.members.iter().enumerate() {
                                let a = &d.obs_actions[m[0]];
                                if a["action"] != "play" {
                                    continue;
                                }
                                let card = &s["hand"][a["card_index"].as_u64().unwrap() as usize];
                                if card["id"] == *focus {
                                    let delta = logits[c] - logits[i];
                                    gap = Some(delta);
                                    if suppress_floor == Some(d.floor) {
                                        if i == c {
                                            if let Some((alt, _)) = logits
                                                .iter()
                                                .enumerate()
                                                .filter(|(j, _)| {
                                                    let other = &d.obs_actions[d.members[*j][0]];
                                                    other["action"] != "play"
                                                        || other["card_index"].as_u64().is_none_or(
                                                            |n| {
                                                                s["hand"][n as usize]["id"]
                                                                    != *focus
                                                            },
                                                        )
                                                })
                                                .max_by(|a, b| a.1.total_cmp(b.1))
                                            {
                                                c = alt;
                                                changed = true;
                                            }
                                        }
                                    } else if margin > 0. && delta <= margin && c != i {
                                        c = i;
                                        changed = true;
                                    }
                                    break;
                                }
                            }
                            let prior = c;
                            if discard_bias > 0.0
                                && matches!(
                                    s["choice"]["kind"].as_str(),
                                    Some("discard_from_hand" | "discard_from_hand_and_draw")
                                )
                            {
                                let mut best = logits[c];
                                for (i, m) in d.members.iter().enumerate() {
                                    let a = &d.obs_actions[m[0]];
                                    let Some(indices) = a["selection"].as_array() else {
                                        continue;
                                    };
                                    let count = indices
                                        .iter()
                                        .filter_map(|index| {
                                            let opt =
                                                &s["choice"]["options"][index.as_u64()? as usize];
                                            let n = opt["hand_index"].as_u64()? as usize;
                                            let uid = cs.player.hand.get(n)?;
                                            (cs.player.sly_this_combat.contains(uid)
                                                && opt["id"] == s["hand"][n]["id"])
                                                .then_some(())
                                        })
                                        .count();
                                    let score = logits[i] + discard_bias * (count as f32);
                                    if score > best {
                                        best = score;
                                        c = i;
                                    }
                                }
                            }
                            let granted: Vec<_> = cs
                                .player
                                .hand
                                .iter()
                                .enumerate()
                                .filter(|(_, uid)| cs.player.sly_this_combat.contains(uid))
                                .map(|(i, _)| s["hand"][i]["id"].clone())
                                .collect();
                            evidence.push(json!({"gap":gap,"redirect":prior!=c,"changed":changed,"energy":s["player"]["energy"],"granted":granted,"events":events,"n":cs.player.sly_this_combat.len()}));
                        }
                        let a = &d.obs_actions[d.members[c][0]];
                        let hp: i64 = s["enemies"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|e| e["hp"].as_i64().unwrap().max(0))
                            .sum();
                        let hand: Vec<_> = s["hand"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| &x["id"])
                            .collect();
                        trace.push(json!([
                            v.fight,
                            v.room,
                            v.turn,
                            hp,
                            a["card_index"]
                                .as_u64()
                                .map(|i| &s["hand"][i as usize]["id"]),
                            s["exhaust"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .map(|x| x[1].as_i64().unwrap())
                                .sum::<i64>(),
                            a["action"],
                            s["player"]["hp"],
                            d.act,
                            hand,
                            d.floor
                        ]));
                    }
                    step = env.step(c);
                }
            }
        }
    }
}
