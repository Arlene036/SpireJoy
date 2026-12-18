#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_id_preserves_copies_and_removal() {
        let mut p = Prior::new();
        let a = (0, "A".to_owned());
        let b = (0, "B".to_owned());
        p.observe(vec![a.clone(), a.clone(), b.clone()]);
        p.observe(vec![b.clone(), a.clone(), a.clone()]);
        assert_eq!(p.order.len(), 3);
        assert_eq!(p.order[0].1, "A");
        assert_eq!(p.order[1].2, 2);
        p.observe(vec![b]);
        assert_eq!(p.order.len(), 1);
        assert_eq!(p.order[0].1, "B");
    }
    #[test]
    fn only_known_legal_offers_receive_context() {
        let mut p = Prior::new();
        p.graph = json!({"sources":{"A":[["B","C"]]},"targets":{"7":"B"}});
        p.lambda = 1.0;
        p.observe(vec![(0, "A".to_string()), (0, "unknown".to_string())]);
        let candidates = [(17, 7), (17, 9), (18, 7)];
        let mut z = [0., 1., 2.];
        p.apply(0, &candidates, &mut z);
        assert_eq!(z, [1., 1., 2.]);
        p.observe(vec![(0, "A".to_string()), (1, "C".to_string())]);
        p.apply(1, &candidates, &mut z);
        assert_eq!(z, [1.5, 1., 2.]);
        p.lambda = 0.;
        p.apply(2, &candidates, &mut z);
        assert_eq!(z, [1.5, 1., 2.]);
    }
}
