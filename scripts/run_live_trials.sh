#!/usr/bin/env bash
# N live Mininet trials (controller + attack) -> results/live_trials/trial_*.json -> mean/std.
# Run with:  sudo bash scripts/run_live_trials.sh 10 [llm]      (default: LLM off, to isolate detection latency)
set -u
cd "$(dirname "$0")/.."
N="${1:-10}"; LLM=0; [ "${2:-}" = "llm" ] && LLM=1
USER_NAME="${SUDO_USER:-$USER}"
mkdir -p results/live_trials; chown "$USER_NAME" results/live_trials
for i in $(seq 1 "$N"); do
  echo "=== trial $i/$N (LLM=$LLM) ==="
  mn -c >/dev/null 2>&1
  rm -f results/mitigation_log.jsonl results/attack_start.json results/legit_*.json results/incident_reports.jsonl
  sudo -u "$USER_NAME" env SENTINEL_USE_LLM=$LLM .venv/bin/python controller/run.py > results/live_trials/controller_$i.log 2>&1 &
  CPID=$!
  sleep 6
  python3 testbed/topo.py --no-cli > results/live_trials/topo_$i.log 2>&1
  sleep $([ $LLM = 1 ] && echo 45 || echo 3)
  sudo -u "$USER_NAME" .venv/bin/python -m sentinel.evaluate > /dev/null 2>&1
  cp results/run_eval.json "results/live_trials/trial_$i.json" 2>/dev/null
  pkill -P "$CPID" 2>/dev/null; kill "$CPID" 2>/dev/null; sleep 2
done
chown -R "$USER_NAME" results/live_trials results 2>/dev/null
sudo -u "$USER_NAME" .venv/bin/python -m sentinel.aggregate_live
