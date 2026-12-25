#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check knowledge/partition21_checks.rs runs/g14/fast/build/examples/relearn21.rs
dir=runs/g21/checks
mkdir -p "$dir/src"
{
  sed 's/^fn /pub fn /' knowledge/partition21.rs
  cat knowledge/partition21_checks.rs
} >"$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml runs/graph/checks/Cargo.lock "$dir/"
(cd "$dir" && cargo +1.99.1 nextest run --workspace --locked --offline && cargo +1.99.1 test --workspace --doc --locked --offline)
bash knowledge/check20.sh
node knowledge/check21.cjs
