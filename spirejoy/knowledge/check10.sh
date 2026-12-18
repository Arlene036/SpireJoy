#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check9.sh
node knowledge/check10.cjs
rustfmt +1.99.1 --edition 2021 --check knowledge/message10.rs knowledge/message10_checks.rs knowledge/links10.rs runs/g10/build/examples/message10.rs
(cd runs/g10/build && cargo +1.99.1 clippy --release --example message10 --offline --locked -j 2 -- -D warnings)
dir=runs/g10/checks
mkdir -p "$dir/src"
{
  echo 'use serde_json::Value;'
  sed 's/^fn /pub fn /' knowledge/links10.rs knowledge/message10.rs
  cat knowledge/message10_checks.rs
} >"$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml "$dir/"
cp runs/graph/checks/Cargo.lock "$dir/"
cd "$dir"
cargo +1.99.1 nextest run --workspace --locked --offline
cargo +1.99.1 test --workspace --doc --locked --offline
