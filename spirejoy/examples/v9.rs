//! On-policy trajectories and reservoir-sampled menu interventions, A10.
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
    replay_root: Option<usize>,
    build: E2eNet,
    combat: E2eNet,
    draft: Option<E2eNet>,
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
        } else if d.dtype == dt::CARD_REWARD {
            self.draft
                .as_ref()
                .unwrap_or(&self.build)
                .forward_row(&row)
                .unwrap()
        } else {
            self.build.forward_row(&row).unwrap()
        };
        assert_eq!(z.len(), d.members.len());
        (row, z, h)
    }
}

use std::{cell::RefCell, fs::File};
use sts2_core::event_log::{self, EventLogEntry as E, LogCreature as L, Observed};
thread_local! {static EVENTS: RefCell<Vec<Value>> = const {RefCell::new(Vec::new())};}

// Optional post-game diagnostics. Receiver and instance identities are
// local to a single combat. No observer data enters tokens or actions.
thread_local! { static DETAIL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

fn owner(c: L) -> Value {
    match c {
        L::Player(_) => json!("self"),
        L::Monster { uid, .. } => json!(uid),
    }
}

fn status_at(s: &sts2_core::CombatState, uid: u32) -> Vec<Value> {
    s.creatures
        .iter()
        .find(|c| c.id.get() == uid)
        .into_iter()
        .flat_map(|c| c.powers.iter())
        .filter_map(|u| s.powers.get_by_id(u.0))
        .map(|p| json!([format!("{:?}", p.kind), p.id.get(), p.amount]))
        .collect()
}

fn sink(s: &sts2_core::CombatState, event: Observed) {
    let detail = match event {
        Observed::Begin => json!(["begin"]),
        Observed::EnergyGain(n) => json!(["gain", n]),
        Observed::Entry(e, id) => {
            let u = id.map_or(0, |x| x.0.get());
            let mut row = match e {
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
            };
            if DETAIL.get() {
                let info = match e {
                    E::DamageReceived {
                        receiver: L::Monster { uid, .. },
                        dealer,
                        unblocked,
                        ..
                    } => Some(json!([dealer.map(owner), unblocked, status_at(s, uid)])),
                    E::PowerReceived {
                        receiver, applier, ..
                    } => Some(json!([owner(receiver), applier.map(owner)])),
                    E::PowerFlashed { creature, .. } => Some(owner(creature)),
                    _ => None,
                };
                if let Some(info) = info {
                    row.as_array_mut().unwrap().push(info);
                }
            }
            row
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
    fights: BTreeMap<usize, Value>,
    current: Option<usize>,
}
impl History {
    fn advance(&mut self, env: &mut E2eEnv, a: Option<usize>) -> Step {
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
                if d.act == 3 && v.room == "boss" {
                    self.current = Some(v.fight);
                    self.fights
                        .entry(v.fight)
                        .or_insert_with(|| json!({"boss":v.encounter_id,"events":[],"turns":0}));
                    self.fights.get_mut(&v.fight).unwrap()["turns"] = json!(v.turn);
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
    // natural reward menu for ranking, without increasing its PPO weight.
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
            } else if !natural || dtype != dt::CARD_REWARD {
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
        let mut seen = 0u64;
        let mut picks = vec![];
        let mut removals = 0;
        let mut counts = [0usize; 2];
        let start = writer.count;
        let mut step = path.history.advance(&mut path.env, path.first);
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
                    return Ok(
                        json!({"won":t.outcome=="won","floor":t.floor,"bosses":path.history.fights,
             "picks":picks,"removals":removals,"visits":visits,"deck":deck,"start":start,"end":writer.count,"counts":counts}),
                    );
                }
                Step::Decision(d) => {
                    let (row, z, h) = self.policy(&d, &path.env, &mut path.cache);
                    let c = if mode == "eval" || mode == "panel" {
                        argmax(&z)
                    } else {
                        draw(&z, &mut path.rng)
                    };
                    counts[usize::from(row.is_combat)] += 1;
                    if row.cls_kind[c] == sts2_e2e::contracts::ak::SHOP_REMOVE_CARD {
                        removals += 1;
                    }
                    if d.dtype == dt::CARD_REWARD {
                        let i = usize::from(d.act) - 1;
                        visits[i] += 1;
                        // A sweep samples one menu or replays the supplied index.
                        // A scheduled index is never passed to the policy.
                        seen += 1;
                        let period = match mode {
                            "train" | "confirm" => visits[i] as u64,
                            "sweep" => seen,
                            _ => 0,
                        };
                        let take = match self.replay_root {
                            Some(index) => writer.count == index,
                            None => period > 0 && next(&mut schedule).is_multiple_of(period),
                        };
                        if path.first.is_none() && take {
                            if mode == "sweep" {
                                roots.clear();
                            }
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
                    writer.put(row, z, &h, &d, c)?;
                    step = path.history.advance(&mut path.env, Some(c));
                }
            }
        }
    }
}

fn main() -> io::Result<()> {
    let mut args: Vec<_> = std::env::args().collect();
    // Counterfactual evaluation. Use one policy for the entire main run,
    // then a second one only AFTER executing a forced menu choice.
    let after = if args.len() >= 11 && args[args.len() - 4] == "--after" {
        let paths = args.split_off(args.len() - 3);
        args.pop();
        let load = |i: usize| -> io::Result<E2eNet> {
            Ok(E2eNet::from_bytes(&std::fs::read(&paths[i])?).unwrap())
        };
        Some(Actor {
            build: load(0)?,
            combat: load(1)?,
            draft: Some(load(2)?),
            replay_root: None,
        })
    } else {
        None
    };
    // A separate projection for reward menus. Keep the original interface
    // and record the actual logits used to sample every action.
    let draft = if args.len() >= 9 && args[args.len() - 2] == "--draft" {
        let path = args.pop().unwrap();
        args.pop();
        Some(E2eNet::from_bytes(&std::fs::read(path)?).unwrap())
    } else {
        None
    };
    assert!(
        args.len() == 7 || (args.len() == 8 && args[5] == "sweep"),
        "build combat role seed train|sweep|confirm|eval|cal|panel|moves|trace-cal|trace-eval rows [sweep_index] [--draft policy] [--after build combat draft]"
    );
    let actor = Actor {
        draft,
        replay_root: args.get(7).map(|n| n.parse().expect("invalid menu index")),
        build: E2eNet::from_bytes(&std::fs::read(&args[1])?).unwrap(),
        combat: E2eNet::from_bytes(&std::fs::read(&args[2])?).unwrap(),
    };
    assert_eq!(actor.build.build(), actor.combat.build());
    if let Some(draft) = &actor.draft {
        assert_eq!(actor.build.build(), draft.build());
    }
    let (role, seed, mode) = (&args[3], &args[4], args[5].as_str());
    // Record the existing uniform sample of public decisions during greedy
    // evaluation. The writer uses a separate RNG, never the policy stream.
    let save_moves = mode == "moves";
    let mode = match mode {
        "moves" => "eval",
        "trace-cal" => {
            DETAIL.set(true);
            "cal"
        }
        "trace-eval" => {
            DETAIL.set(true);
            "eval"
        }
        _ => mode,
    };
    assert!(matches!(
        mode,
        "train" | "sweep" | "confirm" | "eval" | "cal" | "panel"
    ));
    if let Some(suffix) = &after {
        assert!(matches!(mode, "train" | "confirm" | "sweep"));
        assert_eq!(actor.build.build(), suffix.build.build());
        assert_eq!(actor.build.build(), suffix.combat.build());
        assert_eq!(actor.build.build(), suffix.draft.as_ref().unwrap().build());
    }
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
    let mut streams = rng ^ 0x41ed7ac5;
    let mut writer = Writer {
        rows: if save_moves || matches!(mode, "train" | "sweep" | "panel") {
            Some(io::BufWriter::new(File::create(&args[6])?))
        } else {
            None
        },
        count: 0,
        menu_only: mode == "panel",
        states: if matches!(mode, "train" | "sweep") {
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
        history: History::default(),
        first: None,
        rng,
    };
    let mut out = io::BufWriter::new(io::stdout().lock());
    let natural = actor.simulate(path, mode, &mut writer, &mut roots)?;
    if actor.replay_root.is_some() && roots.len() != 1 {
        return Err(io::Error::other("scheduled menu not found"));
    }
    writeln!(out, "{natural}")?;
    // Replay the natural trajectory and its train menus exactly. Hold out
    // two more policy streams per menu without changing the environment RNG.
    // These runs never write any learner rows.
    let repetitions = match mode {
        "confirm" => {
            for _ in 0..4 * roots.len() {
                next(&mut streams);
            }
            4..6
        }
        "sweep" => 0..1,
        _ => 0..4,
    };
    for (act, r) in roots {
        for rep in repetitions.clone() {
            let stream = next(&mut streams);
            for a in 0..r.n {
                let path = PathState {
                    env: r.env.clone(),
                    cache: r.cache.clone(),
                    history: r.history.clone(),
                    first: Some(a),
                    rng: stream,
                };
                let mut end = after.as_ref().unwrap_or(&actor).simulate(
                    path,
                    mode,
                    &mut writer,
                    &mut BTreeMap::new(),
                )?;
                end["fork"] = json!([r.index, act, rep, a, r.n]);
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
