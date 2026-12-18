#[cfg(test)]
mod tests {
    use super::split14;
    use serde_json::json;

    #[test]
    fn mapped_cards_change_without_crossing_skip() {
        let x = [[1.; 10], [0.; 10], [0.1; 10], [1.; 10]];
        let cards = [(17, 41), (17, 3), (17, 1), (18, 0)];
        for (weight, expected) in [(0., [2., 1., 0., 1.9]), (4., [-8., 1., 2., 1.9])] {
            let mut z = [0., 5., 1., 20.];
            split14(
                &cards,
                &x,
                &[2., 1., 0., 1.9],
                &mut z,
                &json!({"conditional":weight}),
            );
            assert_eq!(z, expected);
        }
        let mut z = [2., 4., 9., -2.];
        split14(
            &cards,
            &x,
            &[2., 1., 1., 3.],
            &mut z,
            &json!({"conditional":1.}),
        );
        assert_eq!(z, [-5., 1., 2., 3.]);
    }

    #[test]
    fn singleton_and_unmapped_inputs_have_no_effect() {
        let cards = [(17, 1), (18, 0)];
        for x in [[[0.; 10]; 2], [[1.; 10]; 2]] {
            let mut z = [5., 3.];
            split14(&cards, &x, &[1., 2.], &mut z, &json!({"conditional":4.}));
            assert_eq!(z, [1., 2.]);
        }
        let mut z = [5., 3.];
        split14(&cards, &[[1.; 10]; 2], &[1., 2.], &mut z, &json!({}));
        assert_eq!(z, [5., 3.]);
    }
}
