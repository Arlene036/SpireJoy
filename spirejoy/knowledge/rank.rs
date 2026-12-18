// Remove the common offset among cards. Training conserves their total mass,
// greedy evaluation conserves the maximum so skip keeps its previous status.
fn rank_only(raw: &[f32], z: &mut [f32], offers: &[(u8, i16)], sample: bool) {
    let m = offers.iter().take_while(|(k, _)| *k == 17).count();
    assert!(offers[m..].iter().all(|(k, _)| *k == 18));
    if m == 0 || m == z.len() || raw == z {
        return;
    }
    let norm = |v: &[f32]| {
        let top = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if sample {
            top + 1.5 * v.iter().map(|s| ((s - top) / 1.5).exp()).sum::<f32>().ln()
        } else {
            top
        }
    };
    let a = norm(&raw[..m]);
    let b = norm(&z[..m]);
    for s in &mut z[..m] {
        *s = (*s - b) + a;
    }
}
