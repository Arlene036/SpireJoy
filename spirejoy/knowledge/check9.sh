#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check8.sh
rustfmt +1.99.1 --edition 2021 --check runs/g7/build/examples/cover9.rs runs/g7/build/examples/tail9.rs
(cd runs/g7/build && cargo +1.99.1 clippy --release --example cover9 --example tail9 --offline --locked -j 2 -- -D warnings)
node knowledge/check9.cjs
