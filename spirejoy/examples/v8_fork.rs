//! Paired A10 continuations for public reward menus. Always clone before acting.
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    io::{self, Write},
};
use sts2_e2e::{
    contracts::dt,
    env::*,
    net::{softmax, E2eNet, PolicyRow},
    tokens::{encode_for, TokCache},
};

fn next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn draw(z: &[f32], rng: &mut u64) -> usize {
    let mut u = (next(rng) >> 11) as f64 / ((1u64 << 53) as f64);
    softmax(z)
        .into_iter()
        .position(|p| {
            u -= p;
            u < 0.0
        })
        .unwrap_or(z.len() - 1)
}

fn observation(row: &PolicyRow, z: &[f32], d: &Decision) -> Value {
    json!({"cb":d.row,"dtype":d.dtype,"is_combat":row.is_combat,"logits":z,
        "cat":row.cat,"cont":row.cont,"sec":row.sec,"tok_flags":row.tok_flags,
        "cls_tok":row.cls_tok,"cls_kind":row.cls_kind,"pool_tok":row.pool_tok,
        "pool_vid":row.pool_vid,"pool_w":row.pool_w})
}

struct Actor {
    build: E2eNet,
    combat: E2eNet,
}

impl Actor {
    fn policy(&self, d: &Decision, env: &E2eEnv, cache: &mut TokCache) -> (PolicyRow, Vec<f32>) {
        let row: PolicyRow = encode_for(&self.build, d, env.rm(), cache).unwrap().into();
        let z = if row.is_combat {
            self.combat.logits(&row)
        } else {
            self.build.logits(&row)
        };
        assert_eq!(z.len(), d.members.len());
        (row, z)
    }

    fn suffix(
        &self,
        start: &E2eEnv,
        cache: &TokCache,
        first: usize,
        mut rng: u64,
        practice: bool,
        out: &mut impl Write,
    ) -> io::Result<Value> {
        let mut env = start.clone();
        let mut local = cache.clone();
        let mut step = env.step(first);
        let mut counts = [0usize; 2];
        let mut plays = BTreeMap::<String, usize>::new();
        let mut later_picks = vec![];
        loop {
            match step {
                Step::Terminal(t) => {
                    assert!(matches!(t.outcome, "won" | "lost"), "{:?}", t.error);
                    return Ok(
                        json!({"outcome":t.outcome,"counts":counts,"plays":plays,"picks":later_picks,"floor":t.floor}),
                    );
                }
                Step::Decision(d) => {
                    let (row, z) = self.policy(&d, &env, &mut local);
                    let c = draw(&z, &mut rng);
                    counts[usize::from(row.is_combat)] += 1;
                    if practice {
                        let mut p = observation(&row, &z, &d);
                        p["a"] = json!(c);
                        writeln!(out, "{p}")?;
                    }
                    if let Some(v) = &d.combat {
                        let a = &d.obs_actions[d.members[c][0]];
                        if a["action"] == "play" {
                            if let Some(i) = a["card_index"].as_u64() {
                                if let Some(id) = v.snap["hand"][i as usize]["id"].as_str() {
                                    *plays.entry(id.to_owned()).or_default() += 1;
                                }
                            }
                        }
                    }
                    if d.dtype == dt::CARD_REWARD {
                        let l = &self.build.header().layout;
                        later_picks.push((
                            row.cls_kind[c],
                            row.cat[row.cls_tok[c] as usize * l.n_cat + l.main_col],
                        ));
                    }
                    step = env.step(c);
                }
            }
        }
    }
}

fn main() -> io::Result<()> {
    run(None)
}

pub fn run(fixed: Option<[usize; 3]>) -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert_eq!(
        args.len(),
        7 + usize::from(fixed.is_some()),
        "build combat role seed repeats practice_act"
    );
    let actor = Actor {
        build: E2eNet::from_bytes(&std::fs::read(&args[1])?).unwrap(),
        combat: E2eNet::from_bytes(&std::fs::read(&args[2])?).unwrap(),
    };
    assert_eq!(actor.build.build(), actor.combat.build());
    let (role, seed) = (&args[3], &args[4]);
    let repeats = args[5].parse::<usize>().unwrap();
    let practice_act = args[6].parse::<u8>().unwrap();
    let character = parse_character_for(role, actor.build.build().unwrap()).unwrap();
    let mut env = E2eEnv::over_run(
        new_run_from_game_seed_for(seed, character, 10).unwrap(),
        seed.parse().unwrap(),
    );
    let mut cache = TokCache::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    let mut rng = seed.parse::<u64>().unwrap()
        ^ if role == "Silent" {
            0x9aba60f
        } else {
            0x1edc344
        };
    let mut schedule = rng ^ 0xd573a35;
    let offsets: [usize; 3] = std::array::from_fn(|_| (next(&mut schedule) % 5) as usize);
    let offsets = fixed.unwrap_or(offsets);
    let mut visits = [0; 3];
    let mut step = env.reset();
    loop {
        match step {
            Step::Terminal(t) => {
                assert!(matches!(t.outcome, "won" | "lost"), "{:?}", t.error);
                writeln!(
                    out,
                    "{}",
                    json!({"done":true,"role":role,"start":seed,"outcome":t.outcome,"visits":visits,"offsets":offsets})
                )?;
                return out.flush();
            }
            Step::Decision(d) => {
                let (row, z) = actor.policy(&d, &env, &mut cache);
                let natural = draw(&z, &mut rng);
                if d.dtype == dt::CARD_REWARD {
                    let act = usize::from(d.act) - 1;
                    let at = visits[act];
                    visits[act] += 1;
                    if at == offsets[act] {
                        let l = &actor.build.header().layout;
                        let offers: Vec<_> = row
                            .cls_tok
                            .iter()
                            .map(|&i| row.cat[i as usize * l.n_cat + l.main_col])
                            .collect();
                        let mut root = observation(&row, &z, &d);
                        root["a"] = json!(natural);
                        writeln!(
                            out,
                            "{}",
                            json!({"root":root,"act":d.act,"floor":d.floor,"offers":offers,"ordinal":at})
                        )?;
                        for rep in 0..repeats {
                            let stream = next(&mut schedule);
                            let practice = practice_act == d.act && rep == 0;
                            for first in 0..z.len() {
                                let end = actor
                                    .suffix(&env, &cache, first, stream, practice, &mut out)?;
                                writeln!(
                                    out,
                                    "{}",
                                    json!({"branch":first,"rep":rep,"practice":practice,"end":end})
                                )?;
                            }
                        }
                        out.flush()?;
                    }
                }
                step = env.step(natural);
            }
        }
    }
}
