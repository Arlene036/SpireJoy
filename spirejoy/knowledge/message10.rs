// Project only visible neighbors into the draft tokens. We never mutate the deck tokens.
fn message_rms(x: &[f32]) -> f32 {
    (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-6).sqrt()
}

fn messages(
    hidden: &mut [f32],
    visible: &[usize],
    choices: &[usize],
    edges: &[Vec<[bool; 2]>],
    weights: &[[f32; 256]; 4],
    gain: f32,
) {
    if gain == 0.0 {
        return;
    }
    assert_eq!(edges.len(), choices.len());
    for (&choice, incoming) in choices.iter().zip(edges) {
        let mut update = [0.0; 256];
        let target = &hidden[choice * 256..(choice + 1) * 256];
        let scale = message_rms(target);
        for d in 0..2 {
            let mut avg = [0.0; 256];
            let mut count = 0;
            for (i, &raw) in visible.iter().enumerate() {
                if incoming[raw][d] {
                    let neighbor = &hidden[i * 256..(i + 1) * 256];
                    let norm = message_rms(neighbor);
                    for (v, u) in avg.iter_mut().zip(neighbor) {
                        *v += u / norm;
                    }
                    count += 1;
                }
            }
            if count != 0 {
                for k in 0..256 {
                    update[k] += (avg[k] / count as f32)
                        * (weights[d][k] + weights[d + 2][k] * target[k] / scale);
                }
            }
        }
        for (v, u) in hidden[choice * 256..(choice + 1) * 256]
            .iter_mut()
            .zip(update)
        {
            *v += scale * gain * u;
        }
    }
}
