// All inputs are aggregate properties of directional matches. No per-card parameters.
fn encode(graph: &Value, deck: &[&str], name: &str, act: u8) -> [f32; 10] {
    let [f, h] = features(graph, deck, name);
    let peak = |rows: &Vec<[f64; 4]>, i: usize| rows.iter().map(|row| row[i]).fold(0., f64::max);
    let gap = peak(&f, 1);
    let supply = peak(&h, 1);
    let coverage = peak(&h, 2);
    let connected = gap.max(supply);
    let count = deck.iter().filter(|&&t| t == name).count() as f64;
    let n = f.len() as f64;
    [
        gap,
        n / (n + 2.),
        peak(&f, 2),
        peak(&f, 3),
        supply,
        coverage,
        gap * (1. - coverage),
        gap * supply,
        connected * count / (count + 1.),
        connected * (f64::from(act) - 1.) / 2.,
    ]
    .map(|x| x as f32)
}

impl Prior {
    pub fn augment(
        &mut self,
        index: usize,
        offers: &[(u8, i16)],
        row: &sts2_e2e::net::PolicyRow,
        net: &sts2_e2e::net::E2eNet,
        z: &mut Vec<f32>,
        act: u8,
    ) {
        let deck: Vec<_> = self
            .order
            .iter()
            .map(|(_, name, _)| name.as_str())
            .collect();
        let mut x = vec![[0f32; 10]; offers.len()];
        let mut valid = vec![];
        for (i, &(kind, id)) in offers.iter().enumerate() {
            if kind == 17 {
                if let Some(name) = self.graph["targets"][id.to_string()].as_str() {
                    valid.push(i);
                    x[i] = encode(&self.graph, &deck, name, act);
                }
            }
        }
        if self.model["rotate"] == true && !valid.is_empty() {
            let before = x.clone();
            for (a, &i) in valid.iter().enumerate() {
                x[i] = before[valid[(a + 1) % valid.len()]];
            }
        }
        let scale = self.model["scale"].as_f64().unwrap_or(0.) as f32;
        let raw = z.clone();
        if scale != 0. && x.iter().flatten().any(|&v| v != 0.) {
            let w = self.model["projection"].as_array().unwrap();
            assert_eq!(w.len(), 10);
            let mut residual = vec![[0f32; 256]; offers.len()];
            for (out, features) in residual.iter_mut().zip(&x) {
                for (&v, params) in features.iter().zip(w) {
                    if v == 0. {
                        continue;
                    }
                    let params = params.as_array().unwrap();
                    assert_eq!(params.len(), 256);
                    for (a, p) in out.iter_mut().zip(params) {
                        *a += v * p.as_f64().unwrap() as f32;
                    }
                }
            }
            *z = net.forward_with_relations(row, &residual, scale).unwrap().0;
        }
        let delta: Vec<_> = z.iter().zip(&raw).map(|(a, b)| a - b).collect();
        self.rows.push(json!([index, deck, delta, raw, x, z]));
    }
}
