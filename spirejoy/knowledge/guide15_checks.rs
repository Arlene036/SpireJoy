#[test]
fn conditional_prior_retains_take_boundary() {
    let graph = serde_json::json!({"targets":{"1":"a","2":"b"}});
    let offers = [(17, 1), (17, 2), (17, 3), (18, 0)];
    let raw = [1., 0.9, 0.5, 0.4];
    let mut z = raw;
    let mut x = [[0.; 10]; 4];
    x[1][0] = 1.;
    x[2][0] = 1.;
    guide15(
        &graph,
        &offers,
        &x,
        &raw,
        &mut z,
        &serde_json::json!({"lambda":4.}),
    );
    assert_eq!(z[1], 1.);
    assert!(z[0] < z[1]);
    assert_eq!(z[2..], raw[2..]);
    guide15(&graph, &offers, &x, &raw, &mut z, &serde_json::json!({}));
    assert_eq!(z, raw);
}

#[test]
fn no_known_target_falls_back_to_base() {
    let graph = serde_json::json!({"targets":{}});
    let raw = [1., 0.5];
    let mut z = [0., 0.];
    guide15(
        &graph,
        &[(17, 3), (18, 0)],
        &[[1.; 10]; 2],
        &raw,
        &mut z,
        &serde_json::json!({"lambda":6.}),
    );
    assert_eq!(z, raw);
}
