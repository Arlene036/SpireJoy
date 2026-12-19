#[test]
fn mixture_keeps_skip_and_unmapped_probability() {
    let raw = [13., 4., -2., 8.];
    let mut z = raw;
    let mut x = [[0.; 10]; 4];
    x[2][4] = 0.9;
    explore_support(&mut z, &x, &[0, 2], 0.35, 6.);
    assert!(z[2] > raw[2] && z[0] < raw[0]);
    assert_eq!(z[1], raw[1]);
    assert_eq!(z[3], raw[3]);
    let sum = |v: [f32; 4]| v.iter().map(|&u| (u as f64 / 1.5).exp()).sum::<f64>();
    assert!((sum(z) / sum(raw) - 1.).abs() < 1e-6);
}
#[test]
fn no_evidence_no_perturbation() {
    let raw = [0., 1., 2.];
    let mut z = raw;
    let mut x = [[0.; 10]; 3];
    explore_support(&mut z, &x, &[0, 1], 0.35, 6.);
    assert_eq!(z, raw);
    x[1][0] = 0.75;
    explore_support(&mut z, &x, &[0, 1], 0., 6.);
    explore_support(&mut z, &x, &[1], 0.35, 6.);
    assert_eq!(z, raw);
}

#[test]
fn aligned_sampling_respects_mass_and_temperature() {
    let raw = [-4., 2., -1., 5.];
    let mut z = raw;
    let mut x = [[0.; 10]; 4];
    x[0][0] = 1.;
    x[0][2] = 1.;
    x[1][4] = 0.4;
    x[1][5] = 0.5;
    prior_start(&mut z, &x, &[0, 1], 3.5);
    assert_eq!(z[2..], raw[2..]);
    let mass = |v: [f32; 4]| {
        v.iter()
            .take(2)
            .map(|&u| (u as f64 / 1.5).exp())
            .sum::<f64>()
    };
    assert!((mass(z) / mass(raw) - 1.).abs() < 1e-6);
    assert!(((z[0] - z[1]) - (raw[0] - raw[1]) - 3.5 * (0.5 - 0.15)).abs() < 1e-6);
    let mut plain = raw;
    prior_start(&mut plain, &x, &[0, 1], 0.);
    prior_start(&mut plain, &x, &[1], 3.5);
    prior_start(&mut plain, &x, &[2, 3], 3.5);
    assert_eq!(plain, raw);
}
