use serde_json::{json, Value};
use std::io::{self, Write};
use sts2_e2e::{
    env::*,
    net::{argmax, E2eNet, PolicyRow},
    tokens::{encode_for, TokCache},
};
fn read() -> String {
    let mut s = String::new();
    if io::stdin().read_line(&mut s).unwrap() == 0 {
        std::process::exit(0)
    }
    s.trim().into()
}
fn send(v: Value) {
    println!("{}", v);
    io::stdout().flush().unwrap()
}
fn main() {
    let net = E2eNet::from_bytes(&std::fs::read("net.e2ew").unwrap()).unwrap();
    loop {
        let request = read();
        if request == "quit" {
            break;
        }
        let p: Vec<_> = request.split_whitespace().collect();
        let character = parse_character_for(p[0], net.build().unwrap()).unwrap();
        let seed = p[1].parse::<i64>().unwrap();
        let rm = new_run_from_game_seed_for(p[1], character, 10).unwrap();
        let mut env = E2eEnv::over_run(rm, seed);
        let mut cache = TokCache::new();
        let mut step = env.reset();
        let mut trace = vec![];
        loop {
            match step {
                Step::Terminal(t) => {
                    send(
                        json!({"outcome":t.outcome,"floor":t.floor,"error":t.error,"trace":trace,"rows":t.rows}),
                    );
                    break;
                }
                Step::Decision(d) => {
                    let row: PolicyRow = encode_for(&net, &d, env.rm(), &mut cache).unwrap().into();
                    let logits = net.logits(&row);
                    let mut c = argmax(&logits);
                    if let Some(o) = &d.ooc {
                        if o.surface == Some("card-pick")
                            && o.run_obs["card_reward_option_ids"]
                                .as_array()
                                .is_some_and(|v| !v.is_empty())
                        {
                            let actions: Vec<_> =
                                d.members.iter().map(|m| &d.actions[m[0]]).collect();
                            send(
                                json!({"deck":o.run_obs["deck"],"cards":o.run_obs["card_reward_option_ids"],"actions":actions,"act":d.act,"floor":d.floor,"teacher":c,"logits":logits}),
                            );
                            c = read().parse().unwrap();
                        }
                    }
                    if let Some(v) = &d.combat {
                        let s = &v.snap;
                        let a = &d.obs_actions[d.members[c][0]];
                        let hp: i64 = s["enemies"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|m| m["hp"].as_i64().unwrap_or(0).max(0))
                            .sum();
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
                                .map(|x| x[1].as_i64().unwrap_or(0))
                                .sum::<i64>(),
                            a["action"],
                            s["player"]["hp"],
                            d.act
                        ]));
                    }
                    step = env.step(c);
                }
            }
        }
    }
}
