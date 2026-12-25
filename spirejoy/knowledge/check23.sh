#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/cross23.rs
bash knowledge/check22.sh
sed -e 's/graph22-probe/graph23-probe/g' -e 's@g22/menus@g23/menus@g' knowledge/check22.cjs | node
