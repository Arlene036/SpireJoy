#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check10.sh
rustfmt +1.99.1 --edition 2021 --check runs/g7/build/examples/streams11.rs runs/g10/build/examples/choice11.rs
(cd runs/g7/build && cargo +1.99.1 clippy --release --example streams11 --offline --locked -j 2 -- -D warnings)
(cd runs/g10/build && cargo +1.99.1 clippy --release --example choice11 --offline --locked -j 2 -- -D warnings)
node knowledge/check11.cjs
