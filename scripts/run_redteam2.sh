#!/usr/bin/env bash
# Runs the whole Step 9b red-team (~25 min on CPU). Logs in results/redteam2_*.log, writes results/.redteam2_done at the end.
cd "$(dirname "$0")/.."
P=.venv/bin/python; rm -f results/.redteam2_done
for sc in borderline flood; do
  for pl in baseline defended; do
    $P -m sentinel.redteam2 --mode adaptive --pipeline $pl --scenario $sc --budget 10 > results/redteam2_${pl}_${sc}_adaptive.log 2>&1
  done
done
for pl in baseline defended; do
  $P -m sentinel.redteam2 --mode static --pipeline $pl --scenario borderline --trials 2 > results/redteam2_${pl}_borderline_static.log 2>&1
done
echo done > results/.redteam2_done
