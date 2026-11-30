#!/usr/bin/env bash
# Usage: bash data/extract_dataset.sh [path/to/CSV-01-12.zip]   (default: newest CSV-01-12*.zip in ~/Downloads)
set -e
cd "$(dirname "$0")"
ZIP="${1:-$(ls -t ~/Downloads/CSV-01-12*.zip 2>/dev/null | head -1)}"
[ -f "$ZIP" ] || { echo "zip not found: pass its path, and make sure the download has finished"; exit 1; }
unzip -o "$ZIP" -d cicddos2019
find cicddos2019 -name '*.csv' -exec ls -lh {} \;
