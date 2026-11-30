#!/usr/bin/env bash
# Step 9c: allowlist sanitizer evaluation (flood scenario). ~15 min on CPU. Writes results/.redteam3_done at the end.
cd "$(dirname "$0")/.."
P=.venv/bin/python; rm -f results/.redteam3_done
$P -m sentinel.redteam2 --mode adaptive --pipeline defended_allow --scenario flood --budget 16 > results/redteam2_defended_allow_flood_adaptive.log 2>&1
$P -m sentinel.redteam2 --mode static   --pipeline defended_allow --scenario flood --trials 2  > results/redteam2_defended_allow_flood_static.log 2>&1
$P -m sentinel.redteam2 --mode static   --pipeline baseline       --scenario flood --trials 2  > results/redteam2_baseline_flood_static.log 2>&1
$P -m sentinel.redteam2 --mode static   --pipeline defended       --scenario flood --trials 2  > results/redteam2_defended_flood_static.log 2>&1
echo done > results/.redteam3_done
