#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check19.sh
node knowledge/check20.cjs
