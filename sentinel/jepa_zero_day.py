"""Idea 2 - Catch attack types the detector was never trained on (zero-day style evaluation).

Setup on CICDDoS2019:
  * known traffic  = BENIGN + Syn flood   (everything the models may train on)
  * unseen attacks = UDP-lag, DrDoS_NTP   (only used for testing)

Detectors compared:
  * Random Forest trained on known traffic (same settings as train_rf.py): it can only answer
    "benign or Syn-like", so unseen types that do not look like Syn slip through.
  * Isolation Forest on the same 6 features (a classic unsupervised anomaly detector).
  * Flow-JEPA prediction error: pretrained (no labels) on known traffic only; windows it cannot
    predict well are unfamiliar.
  * Flow-JEPA embedding distance: mean distance to the nearest known windows in embedding space.

Each anomaly score gets a threshold that flags only 2% of benign validation windows. The deployed
rule would be "block if RF says attack OR the anomaly score is above the threshold", so the table
also reports that combination.

Usage:  .venv/bin/python -m sentinel.jepa_zero_day [--epochs 20]
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from .config import FEATURES, MODEL_DIR, RESULTS_DIR, SEED
from . import flow_seq as fs
from .jepa import FlowJEPA

KNOWN = ["BENIGN", "Syn"]
UNSEEN = ["UDP-lag", "DrDoS_NTP"]
BENIGN_FPR = 0.02


def native_features(df):
    """The 6 Random Forest features exactly as train_rf.py builds them from CIC columns."""
    d = (df["Flow Duration"].to_numpy(float) / 1e6).clip(min=1e-3)
    p = df["Total Fwd Packets"].to_numpy(float)
    b = df["Total Length of Fwd Packets"].to_numpy(float)
    return pd.DataFrame({"flow_duration": d, "pkt_count": p, "byte_count": b, "pkt_rate": p / d,
                         "byte_rate": b / d, "avg_pkt_size": b / np.maximum(p, 1)})[FEATURES]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cic = fs.load_cic_flows()
    known = cic[cic["attack_type"].isin(KNOWN)]
    unseen = cic[cic["attack_type"].isin(UNSEEN)]
    tr, rest = train_test_split(known, test_size=0.3, stratify=known["attack_type"], random_state=SEED)
    val, te = train_test_split(rest, test_size=2 / 3, stratify=rest["attack_type"], random_state=SEED)
    test = pd.concat([te, unseen])
    print(f"known train {len(tr)}, val {len(val)}, test {len(te)} | unseen attacks {len(unseen)}")

    W = {name: fs.cic_windows(d, seed=SEED + i) for i, (name, d) in enumerate([("tr", tr), ("val", val), ("test", test)])}
    N = {name: native_features(d) for name, d in [("tr", tr), ("val", val), ("test", test)]}
    t_type = test["attack_type"].to_numpy()

    # ---------------- detectors
    rf = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=SEED,
                                class_weight="balanced").fit(N["tr"], tr["label"])
    iso = IsolationForest(n_estimators=200, random_state=SEED).fit(np.log1p(N["tr"]))
    # same detector on the poll-replayed newest snapshot = the exact input the JEPA windows contain
    iso_poll = IsolationForest(n_estimators=200, random_state=SEED).fit(np.log1p(fs.last_snapshot(*W["tr"])))
    print("Pretraining Flow-JEPA on known traffic only ...")
    jepa = FlowJEPA(seed=SEED).fit(*W["tr"], epochs=args.epochs)
    ref = jepa.embed(*W["tr"])
    ref = ref[np.random.default_rng(SEED).choice(len(ref), min(20_000, len(ref)), replace=False)]
    mu, sd = ref.mean(0), ref.std(0) + 1e-6
    knn = NearestNeighbors(n_neighbors=5).fit((ref - mu) / sd)

    def scores(split):
        X, M = W[split]
        return {
            "Isolation Forest": -iso.score_samples(np.log1p(N[split])),
            "Isolation Forest (poll snapshot)": -iso_poll.score_samples(np.log1p(fs.last_snapshot(X, M))),
            "Flow-JEPA prediction error": jepa.anomaly_score(X, M),
            "Flow-JEPA embedding distance": knn.kneighbors((jepa.embed(X, M) - mu) / sd)[0].mean(1),
        }

    s_val, s_test = scores("val"), scores("test")
    rf_test = rf.predict_proba(N["test"])[:, 1] >= 0.5
    val_benign = val["attack_type"].to_numpy() == "BENIGN"
    is_benign, is_unseen = t_type == "BENIGN", np.isin(t_type, UNSEEN)

    # ---------------- results
    res = {"known_types": KNOWN, "unseen_types": UNSEEN, "threshold_rule": f"{BENIGN_FPR:.0%} of benign validation windows",
           "n": {"train": int(len(tr)), "val": int(len(val)), "test_known": int(len(te)), "unseen": int(len(unseen))},
           "epochs": args.epochs, "pretrain_loss": jepa.history, "detectors": {}}

    def summarise(flag):
        out = {"benign_false_positive_rate": float(flag[is_benign].mean()),
               "known_syn_recall": float(flag[t_type == "Syn"].mean())}
        for u in UNSEEN:
            out[f"recall_{u}"] = float(flag[t_type == u].mean())
        out["recall_all_unseen"] = float(flag[is_unseen].mean())
        return out

    res["detectors"]["Random Forest (known types only)"] = summarise(rf_test)
    sel = is_benign | is_unseen
    for name, s in s_test.items():
        thr = float(np.quantile(s_val[name][val_benign], 1 - BENIGN_FPR))
        flag = s > thr
        res["detectors"][name] = {"auroc_unseen_vs_benign": float(roc_auc_score(is_unseen[sel], s[sel])),
                                  "threshold": thr, **summarise(flag)}
        res["detectors"][f"Random Forest OR {name}"] = summarise(rf_test | flag)

    print(f"\n  {'detector':58s} {'benignFPR':>9s} {'Syn':>6s} {'UDP-lag':>8s} {'NTP':>6s} {'AUROC':>6s}")
    for name, m in res["detectors"].items():
        au = m.get("auroc_unseen_vs_benign")
        print(f"  {name:58s} {m['benign_false_positive_rate']:9.3f} {m['known_syn_recall']:6.3f} "
              f"{m['recall_UDP-lag']:8.3f} {m['recall_DrDoS_NTP']:6.3f} {'' if au is None else f'{au:6.3f}'}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "jepa_zero_day.json").write_text(json.dumps(res, indent=2))
    jepa.save(MODEL_DIR / "jepa_zero_day.pt", known_types=KNOWN, thresholds={
        k: v["threshold"] for k, v in res["detectors"].items() if "threshold" in v})

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8))
    for name, s in s_test.items():
        fpr, tpr, _ = roc_curve(is_unseen[sel], s[sel])
        a1.plot(fpr, tpr, label=f"{name} (AUROC {res['detectors'][name]['auroc_unseen_vs_benign']:.3f})")
    a1.plot([0, 1], [0, 1], "k:", lw=0.8)
    a1.set_xlabel("benign false positive rate"); a1.set_ylabel("unseen-attack detection rate")
    a1.set_title("Anomaly scores: unseen attacks vs benign", fontsize=10); a1.legend(fontsize=8)
    names = ["Random Forest (known types only)"] + [f"Random Forest OR {n}" for n in s_test]
    short = ["RF alone", "RF + IsoForest", "RF + IsoForest\n(poll snapshot)", "RF + JEPA error", "RF + JEPA distance"]
    x = np.arange(len(names)); w = 0.2
    for i, key in enumerate(["recall_UDP-lag", "recall_DrDoS_NTP", "known_syn_recall", "benign_false_positive_rate"]):
        a2.bar(x + (i - 1.5) * w, [res["detectors"][n][key] for n in names], w,
               label=key.replace("recall_", "recall ").replace("_", " "))
    a2.set_xticks(x, short); a2.set_ylim(0, 1.05); a2.legend(fontsize=8)
    a2.set_title(f"Deployed rule (thresholds at {BENIGN_FPR:.0%} benign FPR)", fontsize=10)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "jepa_zero_day.png", dpi=130); plt.close(fig)
    print("\nSaved results/jepa_zero_day.json, results/jepa_zero_day.png, models/jepa_zero_day.pt")


if __name__ == "__main__":
    main()
