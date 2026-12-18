#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check.sh
rustfmt +1.99.1 --edition 2021 --check knowledge/adapter.rs knowledge/adapter_checks.rs runs/g7/build/examples/embedded.rs
(cd runs/g7/build && cargo +1.99.1 clippy --release --example embedded --offline --locked -j 2 -- -D warnings)
# The actor is example-only. Test its actual Rust encoder in a library harness.
dir=runs/g7/checks
mkdir -p "$dir/src"
{
  echo 'use serde_json::Value;'
  sed -n '/^fn features(/,/^}/p' knowledge/relation.rs
  sed -n '/^fn encode(/,/^}/p' knowledge/adapter.rs | sed 's/^fn encode/pub fn encode/'
  cat knowledge/adapter_checks.rs
} >"$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml "$dir/"
cp runs/graph/checks/Cargo.lock "$dir/"
cd "$dir"
cargo +1.99.1 nextest run --workspace --locked --offline
cargo +1.99.1 test --workspace --doc --locked --offline
