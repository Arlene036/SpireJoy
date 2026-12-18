use sts2_core::event_log::joy_probe as probe;

fn opening(history: &History, i: usize) -> Value {
    let b = &history.fights[&i];
    json!([b["events"], b["zones"], b["strength"]])
}

fn activation(i: usize, snap: &Snapshot) -> (u32, usize, usize, Vec<u32>) {
    // Only compare events and zones before the first decision. A changed
    // flag by itself is insufficient evidence that a relic had an effect.
    let mut original = None;
    let mut order = vec![];
    let mut eligible = vec![];
    let slots = snap.env.rm().run_state.relics.len();
    for slot in 0..=slots as u32 {
        probe::configure([0, 0], slot);
        let mut env = snap.env.clone();
        let mut h = History::default();
        h.advance(&mut env, Some(snap.action));
        let check = probe::take();
        assert_eq!(h.current, Some(i));
        let entry = opening(&h, i);
        if let Some(reference) = &original {
            assert_eq!(check.order, order);
            if check.masked && reference != &entry {
                eligible.push(slot);
            }
        } else {
            original = Some(entry);
            order = check.order;
            assert!(!order.is_empty());
        }
    }
    (
        eligible.first().copied().unwrap_or(0),
        eligible.len(),
        slots,
        order,
    )
}

// Keep combat-entry RNG fixed. Stochastic policy draws resynchronize at each turn.
fn choose(z: &[f32], key: u64, turn: u64, ordinal: u64) -> usize {
    if key == 0 {
        return argmax(z);
    }
    let mut rng = key.wrapping_mul(0xd6e8feb86659fd93) ^ (turn << 32) ^ ordinal;
    draw(&z.iter().map(|v| v * 2.).collect::<Vec<_>>(), &mut rng)
}

impl Actor {
    fn intervene(&self, i: usize, snapshot: Snapshot, original: &Value) {
        let job: Value = serde_json::from_str(&std::env::var("JOY_PANEL").unwrap()).unwrap();
        let task = &job[i.to_string()];
        let targets = [0, 1].map(|idx| task[idx].as_u64().unwrap() as u32);
        assert!(targets[0] != targets[1] && !targets.contains(&0));
        let (slot, eligible, slots, order) = activation(i, &snapshot);
        assert!(targets.iter().all(|t| order.contains(t)));
        let name = if slot == 0 {
            String::new()
        } else {
            format!(
                "{:?}",
                snapshot.env.rm().run_state.relics[slot as usize - 1]
            )
        };
        let first = job["first"].as_u64().unwrap();
        let last = job["last"].as_u64().unwrap();
        for stream in first..=last {
            // Four arms for the card pair. Share their controls with a
            // third, independently verified opening relic when available.
            for arm in [0u32, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14, 16] {
                if (arm & 4 != 0 && slot == 0) || (arm == 16 && stream != 0) {
                    continue;
                }
                let start = std::time::Instant::now();
                let mut env = snapshot.env.clone();
                let mut cache = snapshot.cache.clone();
                let cards = if arm == 16 {
                    [u32::MAX, 0]
                } else {
                    [0, 1].map(|j| if arm & (1 << j) != 0 { targets[j] } else { 0 })
                };
                probe::configure(cards, if arm & 4 != 0 { slot } else { 0 });
                let mut h = History::default();
                let mut step = h.advance(&mut env, Some(snapshot.action));
                assert_eq!(h.current, Some(i));
                let mut n = 0;
                let mut denied = 0;
                let mut forced = 0;
                let mut last_turn = None;
                let mut ordinal = 0;
                let exact = stream == 0 && (arm == 0 || arm == 16);
                while h.current == Some(i) {
                    let Step::Decision(d) = &step else {
                        panic!("unexpected terminal")
                    };
                    let (_, mut z, _) = self.policy(d, &env, &mut cache);
                    let turn = d.combat.as_ref().unwrap().turn as u64;
                    if last_turn != Some(turn) {
                        ordinal = 0;
                        last_turn = Some(turn);
                    }
                    let key = if stream == 0 {
                        0
                    } else {
                        stream ^ job["salt"].as_u64().unwrap()
                    };
                    let mut c = choose(&z, key, turn, ordinal);
                    if arm & 8 != 0 {
                        // Sensitivity test: avoid wasting a manual action on a
                        // disabled representative when a different class exists.
                        let hand = &env.rm().combat.as_ref().unwrap().player.hand;
                        let masked: Vec<bool> = d
                            .members
                            .iter()
                            .map(|m| {
                                let a = &d.actions[m[0]];
                                a["action"] == "play"
                                    && cards.contains(
                                        &hand[a["card_index"].as_u64().unwrap() as usize].get(),
                                    )
                            })
                            .collect();
                        assert_eq!(masked.len(), z.len());
                        if masked[c] {
                            if masked.iter().all(|b| *b) {
                                forced += 1;
                            } else {
                                for (logit, invalid) in z.iter_mut().zip(&masked) {
                                    if *invalid {
                                        *logit = f32::NEG_INFINITY;
                                    }
                                }
                                c = choose(&z, key, turn, ordinal);
                                assert!(!masked[c]);
                                denied += 1;
                            }
                        }
                    }
                    if exact {
                        assert!(
                            signature(&env, c, &z) == snapshot.steps[n],
                            "logit, action or pile drift"
                        );
                    }
                    n += 1;
                    ordinal += 1;
                    step = h.advance(&mut env, Some(c));
                    assert!(n < 4096, "nonterminating replay");
                }
                let gate = probe::take();
                assert_eq!(gate.order, order);
                assert_eq!(gate.masked, arm & 4 != 0);
                assert_eq!(
                    gate.blocked,
                    gate.attempted
                        .iter()
                        .copied()
                        .filter(|u| cards.contains(u))
                        .collect::<Vec<_>>()
                );
                let won = match &step {
                    Step::Terminal(t) => {
                        assert!(matches!(t.outcome, "lost" | "won"));
                        t.outcome == "won"
                    }
                    Step::Decision(_) => {
                        assert!(h.current.is_some_and(|x| x != i));
                        true
                    }
                };
                let b = h.fights.remove(&i).unwrap();
                if exact {
                    assert_eq!(n, snapshot.steps.len());
                    assert_eq!(endpoint(&step), snapshot.exit);
                    assert!(&b == original && won, "boss events changed");
                    assert!(targets.iter().all(|u| gate.attempted.contains(u)));
                }
                eprintln!(
                    "{}",
                    json!({"id":i,"arm":arm,"stream":stream,"steps":n,"won":won,"chained":snapshot.chained,
                    "slot":slot,"eligible":eligible,"slots":slots,"name":name,"u":targets,
                    "attempted":gate.attempted,"blocked":gate.blocked,"denied":denied,"forced":forced,
                    "ms":start.elapsed().as_secs_f64()*1000.,"battle":b})
                );
            }
        }
    }
}
