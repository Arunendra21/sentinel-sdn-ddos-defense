"""Step 6 - Evaluate one testbed run: detection latency, false positives, legit-throughput impact.
Usage: .venv/bin/python -m sentinel.evaluate     (after one topo.py run)
"""
import json
from statistics import mean
from .config import RESULTS_DIR

ATTACKER_MAC = "00:00:00:00:00:05"     # atk = 5th host created in testbed/topo.py


def main():
    t_attack = json.loads((RESULTS_DIR / "attack_start.json").read_text())["t"]
    log = [json.loads(l) for l in (RESULTS_DIR / "mitigation_log.jsonl").read_text().splitlines() if l.strip()]
    blocked = {r["src"]: r for r in log}
    out = {
        "attacker_blocked": ATTACKER_MAC in blocked,
        "false_positive_blocks": [m for m in blocked if m != ATTACKER_MAC],
        "detection_latency_s": blocked.get(ATTACKER_MAC, {}).get("latency_from_attack_start_s"),
        "legit_throughput_mbps": {},
    }
    for f in sorted(RESULTS_DIR.glob("legit_*.json")):
        try:
            d = json.loads(f.read_text())
        except Exception:
            out["legit_throughput_mbps"][f.stem] = "no valid iperf output"
            continue
        t0 = d["start"]["timestamp"]["timesecs"]
        pre, post = [], []
        for iv in d["intervals"]:
            (pre if t0 + iv["sum"]["end"] <= t_attack else post).append(iv["sum"]["bits_per_second"] / 1e6)
        out["legit_throughput_mbps"][f.stem] = {
            "before_attack": round(mean(pre), 3) if pre else None,
            "after_attack": round(mean(post), 3) if post else None,
        }
    (RESULTS_DIR / "run_eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
