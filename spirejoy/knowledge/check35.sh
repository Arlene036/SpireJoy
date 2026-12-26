#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/probe35.rs
(cd runs/g14/fast/build && cargo +1.99.1 clippy --locked --offline --example probe35 --no-deps -- -D warnings)
bash knowledge/check34.sh
