#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check18.sh
node knowledge/check19.cjs
