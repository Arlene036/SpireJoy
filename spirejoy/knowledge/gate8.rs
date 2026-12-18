// One shared set of coefficients. Gate each offer by both its features and
// how much its support differs from the mean across the legal menu.
fn rescale(x: &[[f32; 10]], r: &mut [[f32; 256]], model: &Value) {
    let Some(w) = model["gate"].as_array() else {
        return;
    };
    assert_eq!(w.len(), 20);
    let mut mean = [0f32; 10];
    for v in x {
        for (a, z) in mean.iter_mut().zip(v) {
            *a += z / x.len() as f32;
        }
    }
    for (v, row) in x.iter().zip(r) {
        let mut logit = 0.;
        for i in 0..10 {
            logit += v[i] * w[i].as_f64().unwrap() as f32
                + (v[i] - mean[i]) * w[i + 10].as_f64().unwrap() as f32;
        }
        for a in row {
            *a *= 1. + logit.tanh();
        }
    }
}
