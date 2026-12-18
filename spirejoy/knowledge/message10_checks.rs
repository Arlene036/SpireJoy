#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn require_observed_mapped_card_and_direction() {
        let g = json!({"targets":{"4":"a","5":"b","6":"c"},"sources":{"a":[["b"]],"b":[["c"]]}});
        let mut cat = vec![0; 128];
        for (i, id) in [4, 5, 6, 4].into_iter().enumerate() {
            cat[32 * i + 17] = id;
        }
        let e = links(
            &g,
            &["a", "b"],
            &[(17, 5), (17, 4), (18, 5), (17, 7)],
            &[29, 29, 29, 32],
            &cat,
        );
        assert_eq!(e[0][0], [true, false]);
        assert_eq!(e[1][1], [false, true]);
        assert_eq!(e.iter().flatten().flatten().filter(|v| **v).count(), 2);
    }

    #[test]
    fn drop_hidden_and_skip_and_average_visible_messages() {
        let mut x = vec![1.0; 1024];
        x[256..512].fill(-1.);
        let mut w = [[0.; 256]; 4];
        w[0].fill(1.);
        w[1].fill(-1.);
        let e = vec![
            vec![
                [true, false],
                [true, false],
                [false, true],
                [false, false],
                [false, false],
            ],
            vec![[false, false]; 5],
        ];
        let v = [0, 2, 3, 4];
        messages(&mut x, &v, &[2, 3], &e, &w, 2.);
        assert!((x[512] - 5.).abs() < 1e-5);
        assert_eq!(x[768], 1.);
        assert_eq!(x[0], 1.);
        let original = x.clone();
        messages(&mut x, &v, &[2, 3], &e, &w, 0.);
        assert_eq!(x, original);
        let both = vec![vec![[true, false]; 5]];
        let mut same = vec![1.; 1024];
        messages(&mut same, &v, &[2], &both, &w, 2.);
        assert!((same[512] - 3.).abs() < 1e-5);
    }

    #[test]
    fn no_parameters_is_exact_identity() {
        let mut x = vec![0.0; 512];
        x[0] = 1.;
        let original = x.clone();
        messages(
            &mut x,
            &[0, 1],
            &[1],
            &[vec![[true, true], [false, false]]],
            &edge_weights(&json!({})),
            32.,
        );
        assert_eq!(x, original);
    }
}
