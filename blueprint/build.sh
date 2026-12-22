#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LEAN_NUM_THREADS=2 LAKE_JOBS=1
python3 scripts/packages.py
python3 scripts/manual.py Atlas
lake --no-cache build Atlas
mkdir -p _out
output=$(mktemp -d _out/render.XXXXXXXX)
lake --no-cache env lean --run AtlasMain.lean --output "$output"
python3 scripts/site.py "$output/html-multi" "$output/site"
test -s "$output/site/index.html"
if [ -e _out/site ]; then
    mv _out/site "$output/previous"
fi
mv "$output/site" _out/site
