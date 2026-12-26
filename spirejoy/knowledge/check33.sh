#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/case33.rs runs/g14/fast/build/examples/probe33.rs
(cd runs/g14/fast/build && cargo +1.99.1 clippy --locked --offline --example probe33 --example case33 --no-deps -- -D warnings)
bash knowledge/check32.sh
