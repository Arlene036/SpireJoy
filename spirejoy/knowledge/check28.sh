#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check knowledge/combat28.rs runs/g14/fast/build/examples/scratch28.rs
bash knowledge/check27.sh
