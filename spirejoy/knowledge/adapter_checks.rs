#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn incoming_gap_depends_on_order_and_coverage() {
        let g = json!({"sources":{"a":[["b","c"]],"x":[["y"]]}});
        let empty = encode(&g, &["x"], "b", 1);
        assert_eq!(empty, [0.; 10]);
        let early = encode(&g, &["a", "x"], "b", 1);
        let late = encode(&g, &["x", "a", "c"], "b", 2);
        assert!(early[2] > late[2]);
        assert_eq!(early[0], 1.);
        assert_eq!(late[0], 0.5);
        assert_eq!(late[9], 0.25);
    }

    #[test]
    fn reverse_supply_is_distinct_from_incoming_gap() {
        let g = json!({"sources":{"b":[["a"],["c"]]}});
        let x = encode(&g, &["a", "a"], "b", 3);
        assert_eq!(x[0], 0.);
        assert_eq!(x[4], 0.5);
        assert_eq!(x[5], 0.5);
        assert_eq!(x[9], 0.5);
    }
}
