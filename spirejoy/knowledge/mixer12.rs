// Both inputs are pre-temperature scores. Never modify legality or add new actions.
fn mix12(x: &[[f32; 10]], raw: &[f32], z: &mut [f32], model: &serde_json::Value) {
    let Some(w) = model["mixer"].as_array() else {
        return;
    };
    assert_eq!(w.len(), 2);
    assert_eq!(raw.len(), x.len());
    assert_eq!(z.len(), x.len());
    let mut weights = [[0f32; 22]; 2];
    for (dst, vals) in weights.iter_mut().zip(w) {
        let values = vals.as_array().unwrap();
        assert_eq!(dst.len(), values.len());
        for (v, t) in dst.iter_mut().zip(values) {
            *v = t.as_f64().unwrap() as f32;
        }
    }
    let mut mean = [0.; 10];
    for row in x {
        for (v, k) in mean.iter_mut().zip(row) {
            *v += k;
        }
    }
    for a in &mut mean {
        *a /= x.len() as f32;
    }
    let top = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for ((r, s), a) in raw.iter().zip(z).zip(x) {
        if a.iter().all(|&v| v == 0.) {
            continue;
        }
        let diff = *s - *r;
        let gap = (top - *r).clamp(0., 10.);
        let mut t = [0.; 22];
        t[..10].copy_from_slice(a);
        for (q, (v, m)) in t[10..20].iter_mut().zip(a.iter().zip(mean)) {
            *q = v - m;
        }
        t[20] = gap / 10.;
        t[21] = (diff / 3.).tanh();
        let [factor, credit] =
            weights.map(|p| p.iter().zip(t).map(|(v, u)| v * u).sum::<f32>().tanh());
        *s += diff * factor + gap * (0.8 * credit);
    }
}
