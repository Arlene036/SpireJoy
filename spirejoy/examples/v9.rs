//! On-policy trajectories and reservoir-sampled menu interventions, A10.
#[path = "v9/exploration.rs"]
mod exploration;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    io::{self, Write},
};
use sts2_e2e::{
    contracts::dt,
    env::*,
    net::{argmax, softmax, E2eNet, PolicyRow},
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

struct Actor {
    build: E2eNet,
    combat: E2eNet,
    reward_audit: Option<E2eNet>,
    explore_suffix: bool,
    compress_tail: bool,
    menu_indices: Option<Vec<usize>>,
    trace: Option<(usize, usize)>,
}

impl Actor {
    fn policy(
        &self,
        d: &Decision,
        env: &E2eEnv,
        cache: &mut TokCache,
    ) -> (PolicyRow, Vec<f32>, Vec<f32>) {
        let row: PolicyRow = encode_for(&self.build, d, env.rm(), cache).unwrap().into();
        let (z, h) = if row.is_combat {
            self.combat.forward_row(&row).unwrap()
        } else {
            let net = if d.dtype == dt::CARD_REWARD {
                self.reward_audit.as_ref().unwrap_or(&self.build)
            } else {
                &self.build
            };
            net.forward_row(&row).unwrap()
        };
        assert_eq!(z.len(), d.members.len());
        (row, z, h)
    }
}

use std::{cell::RefCell, fs::File};
use sts2_core::event_log::{self, EventLogEntry as E, LogCreature as L, Observed};
thread_local! {static EVENTS: RefCell<Vec<Value>> = const {RefCell::new(Vec::new())};}

fn sink(s: &sts2_core::CombatState, event: Observed) {
    let detail = match event {
        Observed::Begin => json!(["begin"]),
        Observed::EnergyGain(n) => json!(["gain", n]),
        Observed::Entry(e, id) => {
            let u = id.map_or(0, |x| x.0.get());
            match e {
                E::CardPlayStarted {
                    card,
                    auto_played,
                    energy_spent,
                    ..
                } => json!(["play", u, card.to_python_name(), auto_played, energy_spent]),
                E::CardPlayFinished { card, .. } => json!(["finish", u, card.to_python_name()]),
                E::CardDrawn {
                    card,
                    from_hand_draw,
                    ..
                } => json!(["draw", u, card.to_python_name(), from_hand_draw]),
                E::CardGenerated {
                    card,
                    pile,
                    by_player,
                    ..
                } => json!(["gen", u, card.to_python_name(), pile, by_player]),
                E::CardDiscarded { card, .. } => json!(["discard", u, card.to_python_name()]),
                E::CardExhausted { card, .. } => json!(["burn", u, card.to_python_name()]),
                E::DamageReceived {
                    receiver: L::Monster { uid, .. },
                    dealer,
                    hp_before,
                    hp_after,
                    ..
                } => json!([
                    "hit",
                    uid,
                    hp_before,
                    hp_after,
                    matches!(dealer, Some(L::Player(_)))
                ]),
                E::DamageReceived {
                    receiver: L::Player(_),
                    blocked,
                    ..
                } => json!(["incoming", blocked]),
                E::BlockGained {
                    receiver: L::Player(_),
                    amount,
                } => json!(["block", amount]),
                E::EnergySpent { amount } => json!(["spend", amount]),
                E::PowerReceived {
                    power,
                    amount,
                    receiver,
                    ..
                } => json!([
                    "power",
                    format!("{power:?}"),
                    amount,
                    matches!(receiver, L::Player(_))
                ]),
                E::PowerFlashed { power, .. } => json!(["flash", format!("{power:?}")]),
                E::MonsterMove { .. } => json!(["enemy"]),
                E::PotionUsed { .. } => json!(["potion"]),
                _ => return,
            }
        }
    };
    EVENTS.with(|q| {
        q.borrow_mut()
            .push(json!([s.round, s.player.energy, s.player.block, detail]))
    });
}

// Only observe actual steps. Encoding can run speculative transitions.
#[derive(Clone, Default)]
struct History {
    // Diagnostic replays use an additional stream, never an observation token.
    early: bool,
    fights: BTreeMap<usize, Value>,
    current: Option<usize>,
}
impl History {
    fn advance(&mut self, env: &mut E2eEnv, a: Option<usize>, first_row: usize) -> Step {
        let old = event_log::set_observer(Some(sink));
        let step = match a {
            Some(c) => env.step(c),
            None => env.reset(),
        };
        event_log::set_observer(old);
        let mut events = EVENTS.with(|q| std::mem::take(&mut *q.borrow_mut()));
        let previous = self.current.take();
        if let Step::Decision(d) = &step {
            if let Some(v) = &d.combat {
                let endgame = d.act == 3 && v.room == "boss";
                if self.early || endgame {
                    self.current = Some(v.fight);
                    let fight = self.fights.entry(v.fight).or_insert_with(|| {
                        let mut battle = json!({"boss":v.encounter_id,"events":[],"turns":0});
                        if !endgame {
                            battle["earlier"] = json!([d.act, d.floor, first_row]);
                        }
                        battle
                    });
                    fight["turns"] = json!(v.turn);
                }
            }
        }
        // A10 can end one boss and deal the next opening hand in ONE env.step.
        let mut owner = previous;
        let mut began = false;
        for e in events.drain(..) {
            if e[3][0] == "begin" {
                assert!(!began, "multiple combat starts in a step");
                began = true;
                owner = self.current;
            }
            if let Some(i) = owner {
                let dest = self.fights.get_mut(&i).unwrap()["events"]
                    .as_array_mut()
                    .unwrap();
                dest.push(json!([dest.len(), e]));
            }
        }
        assert!(
            previous == self.current || self.current.is_none() || began,
            "missing start"
        );
        step
    }
}

struct Root {
    env: E2eEnv,
    cache: TokCache,
    history: History,
    index: usize,
    n: usize,
}
struct Writer {
    rows: Option<io::BufWriter<File>>,
    count: usize,
    menu_only: bool,
    all_rewards: bool,
    states: Option<io::BufWriter<File>>,
    pending: Vec<(usize, PolicyRow, Vec<f32>, u8, usize, usize)>,
    rng: u64,
}
impl Writer {
    fn put(
        &mut self,
        row: PolicyRow,
        z: Vec<f32>,
        h: &[f32],
        d: &Decision,
        c: usize,
    ) -> io::Result<()> {
        if self.menu_only && d.dtype != dt::CARD_REWARD {
            return Ok(());
        }
        if let Some(w) = &mut self.states {
            assert_eq!(h.len(), 256);
            w.write_all(&u32::from(row.is_combat).to_le_bytes())?;
            for x in h {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        if self.rows.is_some() {
            self.pending.push((self.count, row, z, d.dtype, c, d.row));
        }
        self.count += 1;
        Ok(())
    }
    // Preserve the complete state-value chain, but bound the disk cost of PPO
    // by uniformly sampling public rows per trajectory and tower. Keep every
    // natural reward menu for ranking. The dense audit also stores each
    // suffix reward without changing the sampler flags or its random stream.
    fn finish(&mut self, natural: bool) -> io::Result<()> {
        let mut remain = [0usize; 2];
        for (_, r, ..) in &self.pending {
            remain[r.is_combat as usize] += 1;
        }
        let mut budget = if natural { [128usize; 2] } else { [4; 2] };
        for (idx, row, z, dtype, c, cb) in self.pending.drain(..) {
            let t = row.is_combat as usize;
            let take = (next(&mut self.rng) % remain[t] as u64) < budget[t] as u64;
            remain[t] -= 1;
            if take {
                budget[t] -= 1;
            } else if !(natural || self.all_rewards) || dtype != dt::CARD_REWARD {
                continue;
            }
            if let Some(w) = &mut self.rows {
                for x in [
                    row.sec.len(),
                    z.len(),
                    row.pool_w.len(),
                    dtype as usize,
                    row.is_combat as usize,
                    c,
                    cb,
                    idx,
                    take as usize,
                ] {
                    w.write_all(&(x as u32).to_le_bytes())?
                }
                macro_rules! emit {
                    ($field:expr) => {
                        for x in $field {
                            w.write_all(&x.to_le_bytes())?
                        }
                    };
                }
                emit!(&row.cat);
                emit!(&row.cont);
                w.write_all(&row.sec)?;
                w.write_all(&row.tok_flags)?;
                emit!(&row.cls_tok);
                w.write_all(&row.cls_kind)?;
                emit!(&row.pool_tok);
                emit!(&row.pool_vid);
                emit!(&row.pool_w);
                emit!(&z);
            }
        }
        Ok(())
    }
}

struct PathState {
    env: E2eEnv,
    cache: TokCache,
    history: History,
    rng: u64,
    first: Option<usize>,
}

impl Actor {
    fn simulate(
        &self,
        mut path: PathState,
        mode: &str,
        writer: &mut Writer,
        roots: &mut BTreeMap<u8, Root>,
    ) -> io::Result<Value> {
        let mut schedule = path.rng ^ 0xd573a35;
        let mut visits = [0usize; 3];
        let mut picks = vec![];
        let mut removals = 0;
        let mut audit = vec![];
        let mut counts = [0usize; 2];
        let mut exposure = [0usize; 2];
        let start = writer.count;
        let mut step = path
            .history
            .advance(&mut path.env, path.first, writer.count);
        loop {
            match step {
                Step::Terminal(t) => {
                    assert!(matches!(t.outcome, "won" | "lost"), "{:?}", t.error);
                    writer.finish(path.first.is_none())?;
                    let deck: Vec<_> = path
                        .env
                        .rm()
                        .run_state
                        .master_deck
                        .iter()
                        .map(|x| (x.card_id.to_python_name(), x.upgraded))
                        .collect();
                    let mut result = json!({"won":t.outcome=="won","floor":t.floor,"bosses":path.history.fights,
             "picks":picks,"removals":removals,"visits":visits,"deck":deck,"start":start,"end":writer.count,"counts":counts});
                    if path.history.early {
                        let mut earlier = serde_json::Map::new();
                        result["bosses"]
                            .as_object_mut()
                            .unwrap()
                            .retain(|key, value| {
                                if value.get("earlier").is_some() {
                                    earlier.insert(key.clone(), value.take());
                                    false
                                } else {
                                    true
                                }
                            });
                        result["earlier"] = Value::Object(earlier);
                    }
                    if self.trace.is_some() || mode == "audit" {
                        result["audit"] = json!(audit);
                    }
                    if self.explore_suffix && path.first.is_some() {
                        result["explore"] = json!([4, exposure]);
                        if self.compress_tail {
                            result["suffix_law"] = json!("tail4");
                        }
                    }
                    return Ok(result);
                }
                Step::Decision(d) => {
                    let (row, z, h) = self.policy(&d, &path.env, &mut path.cache);
                    let c = if matches!(mode, "eval" | "observe" | "panel" | "audit") {
                        argmax(&z)
                    } else if self.explore_suffix
                        && path.first.is_some()
                        && d.dtype == dt::CARD_REWARD
                    {
                        // Keep the unscaled network output in the PPO file for parity checks.
                        let warm: Vec<_> = if self.compress_tail {
                            exploration::tail_logits(&z)
                        } else {
                            z.iter().map(|x| x * 0.25).collect()
                        };
                        let picked = draw(&warm, &mut path.rng);
                        exposure[0] += 1;
                        exposure[1] += usize::from(softmax(&z)[picked] < 0.001);
                        picked
                    } else {
                        draw(&z, &mut path.rng)
                    };
                    if mode == "audit" {
                        audit.push(json!([d.dtype, d.floor, c, row.cls_kind[c], row.is_combat]));
                    }
                    counts[usize::from(row.is_combat)] += 1;
                    if row.cls_kind[c] == sts2_e2e::contracts::ak::SHOP_REMOVE_CARD {
                        removals += 1;
                    }
                    if self.trace.is_some() && path.first.is_some() {
                        use sts2_e2e::contracts::ak;
                        let l = &self.build.header().layout;
                        let id = |a: usize| row.cat[row.cls_tok[a] as usize * l.n_cat + l.main_col];
                        if row.cls_kind[c] == ak::SHOP_REMOVE_CARD {
                            audit.push(json!(["remove", d.floor, id(c)]));
                        }
                        if let Some(b) = path.history.current {
                            let legal: Vec<_> = (0..z.len())
                                .filter(|&a| matches!(row.cls_kind[a], ak::PLAY | ak::PLAY_TARGET))
                                .map(id)
                                .collect();
                            if !legal.is_empty() {
                                let chosen = matches!(row.cls_kind[c], ak::PLAY | ak::PLAY_TARGET)
                                    .then(|| id(c));
                                audit.push(json!([
                                    "playable",
                                    b,
                                    d.combat.as_ref().unwrap().turn,
                                    legal,
                                    chosen
                                ]));
                            }
                        }
                    }
                    if d.dtype == dt::CARD_REWARD {
                        let i = usize::from(d.act) - 1;
                        visits[i] += 1;
                        if matches!(mode, "train" | "confirm")
                            && path.first.is_none()
                            && match &self.menu_indices {
                                Some(ids) => ids.contains(&writer.count),
                                None => next(&mut schedule).is_multiple_of(visits[i] as u64),
                            }
                        {
                            roots.insert(
                                d.act,
                                Root {
                                    env: path.env.clone(),
                                    cache: path.cache.clone(),
                                    history: path.history.clone(),
                                    index: writer.count,
                                    n: z.len(),
                                },
                            );
                        }
                        let l = &self.build.header().layout;
                        let offers: Vec<_> = row
                            .cls_tok
                            .iter()
                            .zip(&row.cls_kind)
                            .map(|(&i, &k)| (k, row.cat[i as usize * l.n_cat + l.main_col]))
                            .collect();
                        picks.push(json!([d.act, d.floor, offers, c, writer.count]));
                    }
                    // A post-freeze replay. Keep public observations off the trajectory stream.
                    if mode == "observe" {
                        let deck: Vec<_> = path
                            .env
                            .rm()
                            .run_state
                            .master_deck
                            .iter()
                            .map(|x| x.card_id.to_python_name())
                            .collect();
                        let action = &d.actions[d.members[c][0]];
                        let played = d.combat.as_ref().and_then(|v| {
                            if action["action"] != "play" {
                                return None;
                            }
                            let i =
                                action["card_index"].as_u64().expect("manual play index") as usize;
                            Some(&v.snap["hand"][i]["id"])
                        });
                        eprintln!(
                            "{}",
                            json!({"ix":writer.count,"floor":d.floor,"deck":deck,
                             "action":action["action"],"played":played})
                        );
                    }
                    writer.put(row, z, &h, &d, c)?;
                    step = path.history.advance(&mut path.env, Some(c), writer.count);
                }
            }
        }
    }
}

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    assert!(
        matches!(args.len(), 7..=9),
        "build combat role seed train|eval|observe|cal|panel|confirm|audit|explore4|explore4_all|tail4_all|tail4_confirm|tail4_evidence|eval_evidence rows [menu indices JSON] [audit root and option JSON]"
    );
    let menu_indices = args
        .get(7)
        .map(|v| serde_json::from_str::<Vec<usize>>(v).unwrap());
    assert!(
        menu_indices.is_none()
            || matches!(
                args[5].as_str(),
                "train"
                    | "confirm"
                    | "explore4"
                    | "explore4_all"
                    | "tail4_all"
                    | "tail4_confirm"
                    | "tail4_evidence"
            )
    );
    assert!(args[5] != "confirm" || menu_indices.is_some());
    // Optional replay for diagnostics only. Never write policy rows.
    let trace = args
        .get(8)
        .map(|v| serde_json::from_str::<(usize, usize)>(v).unwrap());
    // The audit mode never writes training rows. Pass "-" for an unchanged
    // replay or an alternate Build checkpoint for card rewards alone.
    let reward_audit = if args[5] == "audit" && args[6] != "-" {
        Some(E2eNet::from_bytes(&std::fs::read(&args[6])?).unwrap())
    } else {
        None
    };
    let repeat_tail = args[5] == "tail4_confirm";
    let early = matches!(args[5].as_str(), "eval_evidence" | "tail4_evidence");
    let compress_tail = repeat_tail || matches!(args[5].as_str(), "tail4_all" | "tail4_evidence");
    let all_rewards = compress_tail || args[5] == "explore4_all";
    let explore_suffix = all_rewards || args[5] == "explore4";
    assert!(!explore_suffix || (menu_indices.is_some() && trace.is_none()));
    let actor = Actor {
        explore_suffix,
        compress_tail,
        reward_audit,
        trace,
        menu_indices,
        build: E2eNet::from_bytes(&std::fs::read(&args[1])?).unwrap(),
        combat: E2eNet::from_bytes(&std::fs::read(&args[2])?).unwrap(),
    };
    assert_eq!(actor.build.build(), actor.combat.build());
    if let Some(net) = &actor.reward_audit {
        assert_eq!(actor.build.build(), net.build());
    }
    let (role, seed) = (&args[3], &args[4]);
    let mode = if args[5] == "eval_evidence" {
        "eval"
    } else if repeat_tail {
        "confirm"
    } else if explore_suffix {
        "train"
    } else {
        args[5].as_str()
    };
    assert!(matches!(
        mode,
        "train" | "eval" | "observe" | "cal" | "panel" | "confirm" | "audit"
    ));
    let character = parse_character_for(role, actor.build.build().unwrap()).unwrap();
    let env = E2eEnv::over_run(
        new_run_from_game_seed_for(seed, character, 10).unwrap(),
        seed.parse().unwrap(),
    );
    let rng = seed.parse::<u64>().unwrap()
        ^ if role == "Silent" {
            0x9aba60f
        } else {
            0x1edc344
        };
    // Independent action-sampling streams for a repeatability check. The run,
    // its prefix, model, environment RNG and public state remain identical.
    let mut streams = rng
        ^ if repeat_tail {
            0x73ee4b91c2df08a6
        } else if mode == "confirm" {
            0x1b24f6c8f53aca45
        } else {
            0x41ed7ac5
        };
    let mut writer = Writer {
        rows: if trace.is_none() && (mode == "train" || mode == "panel") {
            Some(io::BufWriter::new(File::create(&args[6])?))
        } else {
            None
        },
        count: 0,
        menu_only: mode == "panel",
        all_rewards,
        states: if trace.is_none() && mode == "train" {
            Some(io::BufWriter::new(File::create(format!("{}.h", args[6]))?))
        } else {
            None
        },
        pending: vec![],
        rng: rng ^ 0xc07ee9,
    };
    let mut roots = BTreeMap::new();
    let path = PathState {
        env,
        cache: TokCache::new(),
        history: History {
            early,
            ..History::default()
        },
        first: None,
        rng,
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    let natural = actor.simulate(path, mode, &mut writer, &mut roots)?;
    if let Some(expected) = &actor.menu_indices {
        let actual: Vec<_> = roots.values().map(|r| r.index).collect();
        assert_eq!(
            &actual, expected,
            "missing, duplicated or out-of-order menu"
        );
    }
    writeln!(out, "{natural}")?;
    for (act, r) in roots {
        for rep in 0..4 {
            let stream = next(&mut streams);
            for a in 0..r.n {
                // Preserve stream advancement even for skipped roots and repeats.
                if trace.is_some_and(|t| t != (r.index, a)) {
                    continue;
                }
                let path = PathState {
                    env: r.env.clone(),
                    cache: r.cache.clone(),
                    history: r.history.clone(),
                    first: Some(a),
                    rng: stream,
                };
                let mut end = actor.simulate(path, mode, &mut writer, &mut BTreeMap::new())?;
                end["fork"] = json!([r.index, act, rep, a, r.n]);
                if repeat_tail {
                    end["action_stream"] = json!(stream);
                }
                writeln!(out, "{end}")?;
            }
        }
    }
    if let Some(w) = writer.rows.as_mut() {
        w.flush()?;
    }
    if let Some(w) = writer.states.as_mut() {
        w.flush()?;
    }
    out.flush()
}
