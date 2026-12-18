#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check knowledge/mixer12.rs runs/g7/build/examples/streams12.rs runs/g10/build/examples/mixer12.rs
(cd runs/g7/build && cargo +1.99.1 clippy --release --example streams12 --offline --locked -j 2 -- -D warnings)
(cd runs/g10/build && cargo +1.99.1 clippy --release --example mixer12 --offline --locked -j 2 -- -D warnings)
bash knowledge/check11.sh
node knowledge/check12.cjs
rustfmt +1.99.1 --edition 2021 --check runs/g10/build/examples/choice12.rs
(cd runs/g10/build && cargo +1.99.1 clippy --release --example choice12 --offline --locked -j 2 -- -D warnings)
