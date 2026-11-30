"""Aggregate results/live_trials/trial_*.json -> mean/std of detection latency, FP count, legit throughput change."""
import json
from statistics import mean, pstdev
from .config import RESULTS_DIR


def main():
    trials = [json.loads(f.read_text()) for f in sorted((RESULTS_DIR / "live_trials").glob("trial_*.json"))]
    lat = [t["detection_latency_s"] for t in trials if t.get("detection_latency_s") is not None]
    drops = []
    for t in trials:
        for v in t["legit_throughput_mbps"].values():
            if isinstance(v, dict) and v.get("before_attack") and v.get("after_attack") is not None:
                drops.append(100 * (v["before_attack"] - v["after_attack"]) / v["before_attack"])
    out = {"trials": len(trials), "attacker_blocked": sum(t["attacker_blocked"] for t in trials),
           "false_positive_trials": sum(bool(t["false_positive_blocks"]) for t in trials),
           "latency_s_mean": round(mean(lat), 3) if lat else None, "latency_s_std": round(pstdev(lat), 3) if lat else None,
           "latency_s_min_max": [round(min(lat), 3), round(max(lat), 3)] if lat else None,
           "legit_throughput_drop_pct_mean": round(mean(drops), 2) if drops else None}
    (RESULTS_DIR / "live_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
