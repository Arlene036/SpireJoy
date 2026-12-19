#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check17.sh
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/confirm18.rs
node knowledge/check18.cjs
