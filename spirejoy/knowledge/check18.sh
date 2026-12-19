#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check17.sh
rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/confirm18.rs
node knowledge/check18.cjs
if [ -e runs/g14/fast/build/examples/legal18.rs ]; then
  rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/legal18.rs
fi
if [ -e runs/g14/fast/build/examples/decision18.rs ]; then
  rustfmt +1.99.1 --edition 2021 --check runs/g14/fast/build/examples/decision18.rs
fi
