#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/nested24.rs runs/g14/fast/build/examples/plays24.rs
bash knowledge/check23.sh
sed -e 's/graph22-probe/graph24-probe/g' -e 's@g22/menus@g24/menus@g' -e 's/length,13)/length,14)/' knowledge/check22.cjs | node
