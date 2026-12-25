#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/scratch26.rs
dir=runs/g26/checks
mkdir -p "$dir/src"
{
  cat <<'RS'
pub struct Head {
    pub model: serde_json::Value,
}
impl Head {
    pub fn apply(&self, x: &[[f32; 10]], valid: &[usize], z: &mut Vec<f32>) -> Vec<f32> {
        let valid = valid.iter().copied();
RS
  cat knowledge/scratch26.rs
  cat <<'RS'
        delta
    }
}
#[test]
fn missing_and_unmapped_are_neutral() {
    let mut scores = vec![0.5, 1., 2.];
    let mut weights = [0.; 10];
    let x = [[1.; 10], [0.; 10], [1.; 10]];
    for n in [0., 0.25, -0.5] {
        weights[0] = n;
        let head = Head { model: serde_json::json!({"coefficients": weights}) };
        assert_eq!(head.apply(&x, &[0, 1], &mut scores), [n, 0., 0.]);
    }
    assert_eq!(scores, [0.25, 1., 2.]);
}
RS
} > "$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml runs/graph/checks/Cargo.lock "$dir/"
(
    cd "$dir"
    cargo +1.99.1 fmt
    cargo +1.99.1 nextest run --workspace --locked --offline
    cargo +1.99.1 test --workspace --doc --locked --offline
)
bash knowledge/check25.sh
