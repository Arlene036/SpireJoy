#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check12.sh
node knowledge/check13.cjs
