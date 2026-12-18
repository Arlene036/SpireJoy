// Greedy limit of the mass-preserving conditional policy. The highest card score
// stays at its original value, so the existing take vs skip decision survives.
fn split14(
    offers: &[(u8, i16)],
    x: &[[f32; 10]],
    raw: &[f32],
    z: &mut [f32],
    model: &serde_json::Value,
) {
    let Some(factor) = model["conditional"].as_f64() else {
        return;
    };
    let factor = factor as f32;
    assert!(factor >= 0.0 && factor.is_finite());
    let mut old_max = f32::NEG_INFINITY;
    let mut new_max = f32::NEG_INFINITY;
    for (i, &(kind, _)) in offers.iter().enumerate() {
        if kind == 17 && x[i].iter().any(|&v| v != 0.0) {
            z[i] = raw[i] + factor * (z[i] - raw[i]);
            old_max = old_max.max(raw[i]);
            new_max = new_max.max(z[i]);
        } else {
            z[i] = raw[i];
        }
    }
    if new_max.is_finite() {
        for (i, &(kind, _)) in offers.iter().enumerate() {
            if kind == 17 && x[i].iter().any(|&v| v != 0.0) {
                z[i] = old_max + (z[i] - new_max);
            }
        }
    }
}
