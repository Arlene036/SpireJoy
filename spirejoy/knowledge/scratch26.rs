// One shared graph projection, initialized from scratch. No learned teacher scores.
let raw = z.clone();
let w: [f32; 10] = serde_json::from_value(self.model["coefficients"].clone()).unwrap();
for i in valid {
    z[i] += x[i].iter().zip(w).map(|(v, a)| v * a).sum::<f32>();
}
let delta: Vec<_> = z.iter().zip(&raw).map(|(a, b)| a - b).collect();
