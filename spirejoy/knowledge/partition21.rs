// Use the training partition, in untempered units, before epsilon exploration.
// The mapped cards share their original total probability. Skip is untouched.
fn log_mass(values: &[f32], mapped: impl Fn(usize) -> bool, peak: f32) -> f32 {
    let sum: f64 = values.iter().enumerate()
        .filter(|(i,_)| mapped(*i))
        .map(|(_,v)| (f64::from(*v - peak) / 1.5).exp()).sum();
    peak + (1.5 * sum.ln()) as f32
}
