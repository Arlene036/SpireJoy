#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/scratch30.rs runs/g14/fast/build/examples/follow30.rs
bash knowledge/check29.sh
