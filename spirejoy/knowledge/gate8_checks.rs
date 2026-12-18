#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn neutral_and_missing_are_identity() {
        let x = [[1.; 10], [0.; 10]];
        let mut r = [[2.; 256], [0.; 256]];
        let keep = r;
        rescale(&x, &mut r, &json!({}));
        rescale(&x, &mut r, &json!({"gate":vec![0.;20]}));
        assert_eq!(r, keep);
    }

    #[test]
    fn centered_gain_includes_skip() {
        let x = [[1.; 10], [0.5; 10], [0.; 10]];
        let mut r = [[1.; 256], [1.; 256], [0.; 256]];
        let mut gate = vec![0.; 20];
        gate[10] = 2.;
        rescale(&x, &mut r, &json!({"gate":gate}));
        assert!((r[0][0] - (1. + 1_f32.tanh())).abs() < 1e-6);
        assert_eq!(r[1], [1.; 256]);
        assert_eq!(r[2], [0.; 256]);
    }
}
