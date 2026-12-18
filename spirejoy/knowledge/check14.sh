#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check knowledge/split14.rs knowledge/split14_checks.rs runs/g14/fast/build/examples/split14.rs runs/g14/fast/build/examples/choice14.rs
dir=runs/g14/checks
mkdir -p "$dir/src"
{
  sed 's/^fn /pub fn /' knowledge/split14.rs
  cat knowledge/split14_checks.rs
} >"$dir/src/lib.rs"
cp runs/graph/checks/Cargo.toml runs/graph/checks/Cargo.lock "$dir/"
(cd "$dir" && cargo +1.99.1 nextest run --workspace --locked --offline && cargo +1.99.1 test --workspace --doc --locked --offline)
(cd runs/g14/fast/build && cargo +1.99.1 clippy --release --examples --locked --offline -j 2 -- -D warnings)
bash knowledge/check13.sh
node knowledge/check14.cjs
