#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
bash knowledge/check17.sh
node knowledge/check18.cjs
