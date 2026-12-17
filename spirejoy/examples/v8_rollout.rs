//! A10 joint-policy rollouts. Emit only public policy rows, never value/PRIV rows.
use serde_json::json;
use std::io::{self, Write};
use sts2_e2e::{
    contracts::dt,
    env::*,
    net::{argmax, softmax, E2eNet, PolicyRow},
    tokens::{encode_for, TokCache},
};

// Independent policy RNG (SplitMix64). Game randomness stays inside E2eEnv.
fn sample(logits: &[f32], state: &mut u64) -> usize {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    let mut u = ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64);
    for (index, p) in softmax(logits).into_iter().enumerate() {
        u -= p;
        if u < 0.0 {
            return index;
        }
    }
    logits.len() - 1
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(
        args.len(),
        6,
        "build.e2ew combat.e2ew role seed sample|greedy"
    );
    let build = E2eNet::from_bytes(&std::fs::read(&args[1])?).unwrap();
    let combat = E2eNet::from_bytes(&std::fs::read(&args[2])?).unwrap();
    assert_eq!(build.build(), combat.build());
    let (role, seed) = (&args[3], &args[4]);
    let training = match args[5].as_str() {
        "sample" => true,
        "greedy" => false,
        _ => panic!("unknown mode"),
    };
    let mut rng = seed.parse::<u64>().unwrap() ^ if role == "Silent" { 0x8a8967 } else { 0x6b08fe };
    let character = parse_character_for(role, build.build().unwrap()).unwrap();
    let mut env = E2eEnv::over_run(
        new_run_from_game_seed_for(seed, character, 10).unwrap(),
        seed.parse().unwrap(),
    );
    let mut cache = TokCache::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let layout = &build.header().layout;
    let mut picks = vec![];
    let mut trace = vec![];
    let mut step = env.reset();
    loop {
        match step {
            Step::Terminal(t) => {
                let deck: Vec<_> = env
                    .rm()
                    .run_state
                    .master_deck
                    .iter()
                    .map(|x| (format!("{:?}", x.card_id), x.upgraded))
                    .collect();
                writeln!(
                    out,
                    "{}",
                    json!({"outcome":t.outcome,"error":t.error,"char":role,"seed":seed,"floor":t.floor,"trace":trace,"deck":deck,"picks":picks})
                )?;
                return out.flush();
            }
            Step::Decision(d) => {
                let row: PolicyRow = encode_for(&build, &d, env.rm(), &mut cache).unwrap().into();
                let net = if row.is_combat { &combat } else { &build };
                let logits = net.logits(&row);
                let c = if training {
                    sample(&logits, &mut rng)
                } else {
                    argmax(&logits)
                };
                if training {
                    writeln!(
                        out,
                        "{}",
                        json!({"cb":d.row,"dtype":d.dtype,"is_combat":row.is_combat,"a":c,"logits":logits,
                        "cat":row.cat,"cont":row.cont,"sec":row.sec,"tok_flags":row.tok_flags,
                        "cls_tok":row.cls_tok,"cls_kind":row.cls_kind,"pool_tok":row.pool_tok,
                        "pool_vid":row.pool_vid,"pool_w":row.pool_w})
                    )?;
                }
                if d.dtype == dt::CARD_REWARD {
                    let offers: Vec<_> = row
                        .cls_tok
                        .iter()
                        .zip(&row.cls_kind)
                        .map(|(&i, &k)| (k, row.cat[i as usize * layout.n_cat + layout.main_col]))
                        .collect();
                    picks.push(json!([d.floor, offers, c]));
                }
                if let Some(v) = &d.combat {
                    let s = &v.snap;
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
