// A separate draw stream selects a multichoice state within each battle.
// Keep the two most recent fights with at least one such decision.
struct CombatRoot {
    env: E2eEnv,
    cache: TokCache,
    fight: usize,
    turn: i64,
    before: usize,
    index: usize,
    probabilities: Vec<f32>,
    action: usize,
    stream: u64,
}

struct CombatPanel {
    seen: usize,
    schedule: u64,
    entries: Vec<CombatRoot>,
}

impl CombatPanel {
    fn consider(
        &mut self,
        path: &PathState,
        view: &CombatView,
        index: usize,
        z: &[f32],
        action: usize,
    ) {
        if z.len() < 2 {
            return;
        }
        if self.entries.last().is_none_or(|r| r.fight != view.fight) {
            if self.entries.len() == 2 {
                self.entries.remove(0);
            }
            self.seen = 0;
        }
        self.seen += 1;
        if !next(&mut self.schedule).is_multiple_of(self.seen as u64) {
            return;
        }
        if self.seen > 1 {
            self.entries.pop();
        }
        let b = &path.history.fights[&view.fight];
        self.entries.push(CombatRoot {
            env: path.env.clone(),
            cache: path.cache.clone(),
            fight: view.fight,
            turn: view.turn,
            before: b["events"].as_array().unwrap().len(),
            index,
            probabilities: z.to_vec(),
            action,
            stream: path.rng,
        });
    }

    fn settle(&self, actor: &Actor, history: &History) -> Vec<Value> {
        self.entries
            .iter()
            .map(|r| {
                let actual = &history.fights[&r.fight];
                let mut prefix = actual.clone();
                let map = prefix.as_object_mut().unwrap();
                map.remove("cleared");
                map.insert("turns".to_string(), json!(r.turn));
                for field in ["events", "observed", "strength", "buckets"] {
                    if let Some(values) = map.get_mut(field) {
                        values.as_array_mut().unwrap().truncate(r.before);
                    }
                }
                // Other logging channels are not consulted by the simulator or scorer.
                map.remove("resources");
                map.remove("zones");
                let mut variants = vec![];
                for a in 0..r.probabilities.len() {
                    let mut env = r.env.clone();
                    let mut cache = r.cache.clone();
                    let mut rng = r.stream;
                    let mut log = History {
                        current: Some(r.fight),
                        fights: BTreeMap::from([(r.fight, prefix.clone())]),
                    };
                    let mut c = a;
                    loop {
                        let step = log.advance(&mut env, Some(c));
                        if let Step::Terminal(t) = &step {
                            assert!(
                                matches!(t.outcome, "won" | "lost" | "capped"),
                                "{:?}",
                                t.error
                            );
                        }
                        if log.current != Some(r.fight) {
                            break;
                        }
                        let Step::Decision(d) = step else {
                            panic!("missing action");
                        };
                        let (row, z, _) = actor.policy(&d, &env, &mut cache);
                        assert!(row.is_combat && d.dtype != dt::CARD_REWARD);
                        c = draw(&z, &mut rng);
                    }
                    let b = &log.fights[&r.fight];
                    if a == r.action {
                        assert_eq!(b["cleared"], actual["cleared"]);
                        assert_eq!(b["events"], actual["events"], "factual replay changed");
                    }
                    let events = &b["events"].as_array().unwrap()[r.before..];
                    variants.push(json!([a, b["cleared"], events]));
                }
                json!([r.index, r.fight, r.turn, r.before, r.action, variants])
            })
            .collect()
    }
}
