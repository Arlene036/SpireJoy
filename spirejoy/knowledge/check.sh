#!/bin/sh
# Run after kg_build.py. Test the embedded prior without recompiling the engine.
set -eu
cd "$(dirname "$0")/.."
node knowledge/verify.mjs
rustfmt +1.99.1 --edition 2021 --check knowledge/prior.rs knowledge/rank.rs knowledge/graph_checks.rs runs/graph/build/examples/graph.rs runs/graph/build/examples/checked.rs runs/graph/build/examples/ranked.rs
(
 cd runs/graph/build
 cargo +1.99.1 check --workspace --all-targets --release --offline --locked -j 2
 cargo +1.99.1 clippy --release --offline --locked --example graph --example checked --example ranked -j 2 -- -D warnings
)
where=runs/graph/checks
mkdir -p "$where/src"
cp runs/graph/build/examples/links.json "$where/src/"
cat knowledge/prior.rs knowledge/graph_checks.rs > "$where/src/lib.rs"
printf '%s\n' '[package]' 'name="prior_checks"' 'version="0.1.0"' 'edition="2021"' '[dependencies]' 'serde_json="1"' > "$where/Cargo.toml"
cd "$where"
cargo +1.99.1 generate-lockfile --offline
cargo +1.99.1 nextest run --workspace --locked --offline
cargo +1.99.1 test --workspace --doc --locked --offline
