#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check knowledge/roll16.rs knowledge/roll16_checks.rs knowledge/aligned16.rs runs/g14/fast/build/examples/aligned16.rs runs/g14/fast/build/examples/roll16.rs
dir=runs/g16/checks
mkdir -p "$dir/src"
{
  sed 's/^fn /pub fn /' knowledge/roll16.rs knowledge/aligned16.rs
  cat knowledge/roll16_checks.rs
} >"$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml runs/graph/checks/Cargo.lock "$dir/"
(cd "$dir" && cargo +1.99.1 nextest run --workspace --locked --offline && cargo +1.99.1 test --workspace --doc --locked --offline)
bash knowledge/check15.sh
node knowledge/check16.cjs
