#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/scratch32.rs
(cd runs/g14/fast/build && cargo +1.99.1 clippy --locked --offline --example scratch32 --no-deps -- -D warnings)
bash knowledge/check31.sh
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/counter32.rs
(cd runs/g14/fast/build && cargo +1.99.1 clippy --locked --offline --example counter32 --no-deps -- -D warnings)
