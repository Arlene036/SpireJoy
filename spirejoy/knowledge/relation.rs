// Each query gets two sets of active relation tokens and one zero-valued null per set.
fn features(graph: &Value, deck: &[&str], name: &str) -> [Vec<[f64; 4]>; 2] {
    let mut out = [vec![], vec![]];
    let mut known = vec![];
    for &card in deck {
        if graph["sources"][card].is_array() && !known.contains(&card) {
            known.push(card)
        }
    }
    for (i, &card) in known.iter().enumerate() {
        let age = if i == 0 {
            1.
        } else if i + 1 == known.len() {
            0.95
        } else {
            0.65
        };
        let copies = deck.iter().filter(|&&s| s == card).count() as f64;
        for group in graph["sources"][card].as_array().unwrap() {
            let g = group.as_array().unwrap();
            if g.iter().any(|t| t == name) {
                let count = deck.iter().filter(|&&s| g.iter().any(|t| t == s)).count() as f64;
                out[0].push([1., 1. / (1. + count), age, copies / (copies + 2.)]);
            }
        }
    }
    if let Some(groups) = graph["sources"][name].as_array() {
        let counts: Vec<_> = groups
            .iter()
            .map(|g| g.as_array().unwrap())
            .filter(|g| !g.is_empty())
            .map(|g| deck.iter().filter(|&&s| g.iter().any(|t| t == s)).count())
            .collect();
        let matches = counts.iter().filter(|&&n| n > 0).count();
        for &count in &counts {
            if count > 0 {
                let n = count as f64;
                out[1].push([
                    1.,
                    n / (n + 2.),
                    matches as f64 / counts.len() as f64,
                    1. / (1. + deck.iter().filter(|&&s| s == name).count() as f64),
                ]);
            }
        }
    }
    out
}

fn relation(
    params: &Value,
    graph: &Value,
    deck: &[&str],
    offers: &[(u8, i16)],
    act: u8,
) -> Vec<f32> {
    let mut values = vec![0.; offers.len()];
    if params.is_null() {
        return values;
    }
    let mut valid = vec![];
    for (i, &(kind, id)) in offers.iter().enumerate() {
        if kind != 17 {
            continue;
        }
        if let Some(name) = graph["targets"][id.to_string()].as_str() {
            valid.push(i);
            let mut sum = 0.;
            for (h, rows) in features(graph, deck, name).iter().enumerate() {
                let w = &params["weights"][h];
                let mut denom = 1.;
                let mut weighted = 0.;
                for row in rows {
                    let dot = |j: usize| {
                        row.iter()
                            .enumerate()
                            .map(|(k, x)| x * w[j][k].as_f64().unwrap())
                            .sum::<f64>()
                    };
                    let e = dot(0).exp();
                    denom += e;
                    weighted += e * dot(1);
                }
                sum += weighted / denom;
            }
            values[i] = (params["scale"].as_f64().unwrap() * f64::from(4 - act) * 2. * sum) as f32;
        }
    }
    if params["rotate"] == true && !valid.is_empty() {
        let base = values.clone();
        for (j, i) in valid.iter().enumerate() {
            values[*i] = base[valid[(j + 1) % valid.len()]];
        }
    }
    values
}
