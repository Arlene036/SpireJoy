// Append to the directed prior. A group already covered by the deck can
// enable a newly offered card even if the reverse edge is absent.
fn support(graph: &Value, deck: &[&str], name: &str) -> f32 {
    let Some(groups) = graph["sources"][name].as_array() else {
        return 0.;
    };
    let mut count = 0;
    let mut covered = 0;
    for g in groups {
        let group = g.as_array().unwrap();
        if !group.is_empty() {
            count += 1;
            covered += usize::from(group.iter().any(|v| deck.contains(&v.as_str().unwrap())));
        }
    }
    covered as f32 / count.max(1) as f32
}

fn dose(
    mode: &str,
    act: u8,
    graph: &Value,
    deck: &[&str],
    offers: &[(u8, i16)],
    values: &mut [f32],
) {
    let mut valid = vec![];
    for (i, &(kind, id)) in offers.iter().enumerate() {
        if kind != 17 {
            continue;
        }
        if let Some(name) = graph["targets"][id.to_string()].as_str() {
            valid.push(i);
            if mode != "forward" {
                values[i] += (1. - values[i]) * support(graph, deck, name);
            }
        }
    }
    if mode == "rotate" && valid.len() > 1 {
        let first = values[valid[0]];
        for pair in valid.windows(2) {
            values[pair[0]] = values[pair[1]];
        }
        values[*valid.last().unwrap()] = first;
    }
    let factor = match mode {
        "off" => 0.,
        "both" | "forward" | "rotate" => [6., 4., 2.][act as usize - 1],
        _ => panic!("invalid graph mode"),
    };
    for x in values {
        *x *= factor;
    }
}
