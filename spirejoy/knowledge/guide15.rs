// Greedy limit of the conditional policy. A connection changes the relative
// ordering of mapped offers. Unknown offers and the take boundary remain fixed.
fn guide15(
    graph: &serde_json::Value,
    offers: &[(u8, i16)],
    x: &[[f32; 10]],
    raw: &[f32],
    z: &mut [f32],
    model: &serde_json::Value,
) {
    let Some(lambda) = model["lambda"].as_f64() else {
        z.copy_from_slice(raw);
        return;
    };
    let lambda = lambda as f32;
    assert!(lambda.is_finite() && lambda >= 0.);
    let mapped = |i: usize| {
        let (kind, id) = offers[i];
        kind == 17 && graph["targets"][id.to_string()].is_string()
    };
    let mut old_max = f32::NEG_INFINITY;
    let mut new_max = f32::NEG_INFINITY;
    let mut active = false;
    for (i, row) in x.iter().enumerate() {
        if mapped(i) {
            if row.iter().any(|&v| v != 0.) {
                active = true;
                let signal = 0.25 * (row[0] * (1. + row[2]) + row[4] * (1. + row[5]));
                let correction = 1.5 * ((z[i] - raw[i]) / 1.5).tanh();
                z[i] = raw[i] + (correction + lambda * signal);
            } else {
                z[i] = raw[i];
            }
            old_max = old_max.max(raw[i]);
            new_max = new_max.max(z[i]);
        } else {
            z[i] = raw[i];
        }
    }
    if active {
        for (i, value) in z.iter_mut().enumerate() {
            if mapped(i) {
                *value = old_max + (*value - new_max);
            }
        }
    }
}
