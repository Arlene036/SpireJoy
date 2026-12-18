#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check7.sh
rustfmt +1.99.1 --edition 2021 --check knowledge/gate8.rs knowledge/gate8_checks.rs runs/g7/build/examples/online8.rs runs/g7/build/examples/gated8.rs
(cd runs/g7/build && cargo +1.99.1 clippy --release --example online8 --example gated8 --example fork8 --offline --locked -j 2 -- -D warnings)
dir=runs/g8/checks
mkdir -p "$dir/src"
{
  echo 'use serde_json::Value;'
  sed 's/^fn rescale/pub fn rescale/' knowledge/gate8.rs
  cat knowledge/gate8_checks.rs
} >"$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml "$dir/"
cp runs/graph/checks/Cargo.lock "$dir/"
cd "$dir"
cargo +1.99.1 nextest run --workspace --locked --offline
cargo +1.99.1 test --workspace --doc --locked --offline
