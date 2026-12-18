#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check knowledge/guide15.rs knowledge/guide15_checks.rs runs/g14/fast/build/examples/guide15.rs runs/g14/fast/build/examples/paired15.rs
dir=runs/g15/checks
mkdir -p "$dir/src"
{
  sed 's/^fn /pub fn /' knowledge/guide15.rs
  cat knowledge/guide15_checks.rs
} >"$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml runs/graph/checks/Cargo.lock "$dir/"
(cd "$dir" && cargo +1.99.1 nextest run --workspace --locked --offline && cargo +1.99.1 test --workspace --doc --locked --offline)
bash knowledge/check14.sh
node knowledge/check15.cjs
