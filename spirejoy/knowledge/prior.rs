// Input consists only of observed deck identities and current legal options.
// Knowledge contains no card-specific offsets, weights, outcome or clip labels.
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub struct Prior {
    graph: Value,
    order: Vec<(u32, String, usize)>,
    pub rows: Vec<Value>,
    lambda: f32,
}
impl Prior {
    pub fn new() -> Self {
        let lambda = std::env::var("SPIRE_K")
            .unwrap_or_default()
            .parse::<f32>()
            .unwrap_or(0.);
        assert!(lambda.is_finite() && (0.0..=4.0).contains(&lambda));
        Self {
            graph: serde_json::from_str(include_str!("links.json")).unwrap(),
            order: vec![],
            rows: vec![],
            lambda,
        }
    }
    pub fn observe(&mut self, deck: Vec<(u32, String)>) {
        // Run-state ids need not be unique outside combat. Disambiguate all
        // copies before updating our chronology from this public observation.
        let mut seen = BTreeMap::new();
        let deck: Vec<_> = deck
            .into_iter()
            .map(|(id, name)| {
                let ordinal = seen.entry((id, name.clone())).or_insert(0usize);
                *ordinal += 1;
                (id, name, *ordinal)
            })
            .collect();
        if self.order == deck {
            return;
        }
        // Updates and removals cannot leave a stale component active. A transformed
        // card is newly observed. Simultaneous additions keep public deck order.
        let expected = deck.len();
        self.order.retain(|x| deck.contains(x));
        for x in deck {
            if !self.order.contains(&x) {
                self.order.push(x);
            }
        }
        assert_eq!(self.order.len(), expected);
    }
    pub fn apply(&mut self, index: usize, offers: &[(u8, i16)], z: &mut [f32]) {
        let mut values = vec![0.0f32; z.len()];
        let mut scores = BTreeMap::<String, f32>::new();
        let deck: Vec<_> = self
            .order
            .iter()
            .map(|(_, name, _)| name.as_str())
            .collect();
        let mut known = Vec::new();
        for &id in &deck {
            if self.graph["sources"][id].is_array() && !known.contains(&id) {
                known.push(id);
            }
        }
        for (pos, &id) in known.iter().enumerate() {
            let weight = if pos == 0 {
                1.0
            } else if pos + 1 == known.len() {
                0.95
            } else {
                0.65
            };
            for group in self.graph["sources"][id].as_array().unwrap() {
                let group = group.as_array().unwrap();
                let covered = deck
                    .iter()
                    .filter(|&&name| group.iter().any(|x| x == name))
                    .count();
                let delta = weight / (1.0 + covered as f32);
                for name in group {
                    let x = scores.entry(name.as_str().unwrap().to_owned()).or_default();
                    *x = 1.0 - (1.0 - *x) * (1.0 - delta);
                }
            }
        }
        for (i, &(kind, vid)) in offers.iter().enumerate() {
            if kind == 17 {
                if let Some(name) = self.graph["targets"][vid.to_string()].as_str() {
                    values[i] = scores.get(name).copied().unwrap_or_default();
                }
            }
        }
        self.rows.push(json!([index, deck, values, z]));
        for (value, k) in z.iter_mut().zip(values) {
            *value += self.lambda * k;
        }
    }
}
