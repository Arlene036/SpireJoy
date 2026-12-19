#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/learn17.rs runs/g14/fast/build/examples/contact17.rs runs/g14/fast/build/examples/refresh17.rs
bash knowledge/check16.sh
node knowledge/verify.mjs
node knowledge/check17.cjs
