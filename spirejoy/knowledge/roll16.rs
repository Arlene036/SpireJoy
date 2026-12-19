// Only on post-decision simulator branches. Never used for PPO actions or rewards.
fn explore_support(z: &mut [f32], x: &[[f32; 10]], valid: &[usize], rho: f64, sharpness: f64) {
    if rho == 0. || valid.len() < 2 {
        return;
    }
    let scores: Vec<_> = valid
        .iter()
        .map(|&i| {
            let r = x[i];
            0.25 * (r[0] * (1. + r[2]) + r[4] * (1. + r[5])) as f64
        })
        .collect();
    let total: f64 = scores.iter().sum();
    if total == 0. {
        return;
    }
    // Keep the absolute mass of known options at the sampler temperature.
    // The common epsilon-uniform mixture comes afterwards.
    let hi = valid
        .iter()
        .map(|&i| z[i] as f64 / 1.5)
        .fold(f64::NEG_INFINITY, f64::max);
    let mass = valid
        .iter()
        .map(|&i| (z[i] as f64 / 1.5 - hi).exp())
        .sum::<f64>();
    let den = scores.iter().map(|s| (s * sharpness).exp()).sum::<f64>();
    for (&i, s) in valid.iter().zip(scores) {
        let p = (z[i] as f64 / 1.5 - hi).exp() / mass;
        let q = (s * sharpness).exp() / den;
        z[i] = (1.5 * (hi + mass.ln() + ((1. - rho) * p + rho * q).ln())) as f32;
    }
}
