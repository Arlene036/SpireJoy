#[path = "../examples/v9/exploration.rs"]
mod exploration;
use exploration::tail_logits;

#[test]
fn preserves_nearby_odds_and_compresses_long_gaps() {
    let a = tail_logits(&[40.0, 36.0, 32.0, 0.0]);
    assert_eq!(a[..3], [0., -1., -2.]);
    assert!((a[3] + 2.0 + 9.0_f32.ln()).abs() < 1e-6);
    assert!(a[2] > a[3] && a[3] > -10.0);
}

#[test]
fn commutes_with_offsets_ties_and_permutations() {
    let a = tail_logits(&[2., 2., -10., -60.]);
    let b = tail_logits(&[-58., 4., -8., 4.]);
    assert_eq!([a[3], a[1], a[2], a[0]], b[..]);
    assert_eq!(tail_logits(&[0.5]), [0.0]);
}
