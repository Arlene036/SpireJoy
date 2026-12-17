//! Compress only the lower tail of warmed card-reward scores.
pub fn tail_logits(scores: &[f32]) -> Vec<f32> {
    assert!(!scores.is_empty() && scores.iter().all(|s| s.is_finite()));
    let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    scores
        .iter()
        .map(|s| {
            let gap = (best - s) * 0.25;
            if gap <= 2.0 {
                -gap
            } else {
                -2.0 - (gap - 2.0).ln_1p()
            }
        })
        .collect()
}
