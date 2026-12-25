#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check24.sh
sed -e 's@g22/menus@g25/menus@g' -e 's/graph22-probe/graph25-probe/g' -e 's/guide/credit/g' knowledge/check22.cjs | node
