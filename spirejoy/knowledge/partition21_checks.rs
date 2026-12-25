#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignore_skip_and_unmapped_even_if_dominant() {
        let mass = log_mass(&[-1.0, 2.0, 1000.0, 20.0], |i| i < 2, 2.0);
        assert!((mass - (2.0 + 1.5 * (-2.0_f32).exp().ln_1p())).abs() < 1e-6);
    }

    #[test]
    fn shift_preserves_total_exploration_mass() {
        let src = [7.0, -1.0, 2.0];
        let dst = [-2.0, 1.0, 4.0];
        let delta = log_mass(&src, |_| true, 7.0) - log_mass(&dst, |_| true, 4.0);
        let corrected = dst.map(|x| x + delta);
        assert!(
            (log_mass(&corrected, |_| true, 4.0 + delta) - log_mass(&src, |_| true, 7.0)).abs()
                < 2e-6
        );
        assert!(corrected[2] > corrected[0]);
    }

    #[test]
    fn one_supported_card_keeps_its_logit() {
        assert_eq!(log_mass(&[10.0, -999.0], |i| i == 1, -999.0), -999.0);
    }
}
