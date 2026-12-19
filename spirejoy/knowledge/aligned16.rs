// First on-policy rollout. All learned relation residuals are zero at startup.
// Match the log partition of mapped actions *before* epsilon exploration.
fn prior_start(z: &mut [f32], x: &[[f32; 10]], valid: &[usize], weight: f64) {
    if valid.len() < 2 || weight == 0. {
        return;
    }
    let support: Vec<_> = valid
        .iter()
        .map(|&i| {
            let r = x[i];
            0.25 * (r[0] * (1. + r[2]) + r[4] * (1. + r[5])) as f64
        })
        .collect();
    if support.iter().all(|&s| s == 0.) {
        return;
    }
    let base: Vec<_> = valid.iter().map(|&i| z[i] as f64 / 1.5).collect();
    let guided: Vec<_> = base
        .iter()
        .zip(&support)
        .map(|(p, s)| p + weight * s / 1.5)
        .collect();
    let lse = |v: &[f64]| {
        let top = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        top + v.iter().map(|a| (a - top).exp()).sum::<f64>().ln()
    };
    let offset = lse(&base) - lse(&guided);
    for (&i, score) in valid.iter().zip(guided) {
        z[i] = (1.5 * (score + offset)) as f32;
    }
}
