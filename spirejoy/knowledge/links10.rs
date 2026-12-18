fn links(
    graph: &Value,
    deck: &[&str],
    offers: &[(u8, i16)],
    sec: &[u8],
    cat: &[i16],
) -> Vec<Vec<[bool; 2]>> {
    let mut result = vec![vec![[false; 2]; sec.len()]; offers.len()];
    assert_eq!(cat.len(), 32 * sec.len());
    let connected = |a: &str, b: &str| {
        graph["sources"][a].as_array().is_some_and(|groups| {
            groups
                .iter()
                .any(|group| group.as_array().is_some_and(|g| g.iter().any(|t| t == b)))
        })
    };
    for (t, &section) in sec.iter().enumerate() {
        if section != 29 {
            continue;
        }
        let Some(a) = graph["targets"][cat[t * 32 + 17].to_string()].as_str() else {
            continue;
        };
        if !deck.contains(&a) {
            continue;
        }
        for (i, &(kind, vid)) in offers.iter().enumerate() {
            if kind == 17 {
                if let Some(b) = graph["targets"][vid.to_string()].as_str() {
                    result[i][t] = [connected(a, b), connected(b, a)];
                }
            }
        }
    }
    result
}

fn edge_weights(model: &Value) -> [[f32; 256]; 4] {
    let mut weights = [[0.0; 256]; 4];
    if let Some(rows) = model["edge"].as_array() {
        assert_eq!(rows.len(), 4);
        for (row, values) in weights.iter_mut().zip(rows) {
            let values = values.as_array().unwrap();
            assert_eq!(values.len(), 256);
            for (v, token) in row.iter_mut().zip(values) {
                *v = token.as_f64().unwrap() as f32;
            }
        }
    }
    weights
}
