"""Step 2 - Offline ML: train + validate the Random Forest 'reflex' and save it.

Usage:  .venv/bin/python -m sentinel.train_rf            # uses real CICDDoS2019 if present, else synthetic
        .venv/bin/python -m sentinel.train_rf --synthetic
"""
import argparse, json, time
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, MODEL_DIR, RESULTS_DIR, FEATURES, LABEL, SEED
from .data_gen import make_flows
from .features import load_cicddos


def load_data(force_synthetic: bool):
    csvs = sorted((DATA_DIR / "cicddos2019").rglob("*.csv")) if not force_synthetic else []
    if csvs:
        df = pd.concat([load_cicddos(c) for c in csvs], ignore_index=True)
        return df, "CICDDoS2019"
    return make_flows(), "SYNTHETIC (pipeline test only)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    df, source = load_data(args.synthetic)
    print(f"Data source: {source} | rows={len(df)} | attack share={df[LABEL].mean():.2f}")
    X, y = df[FEATURES], df[LABEL]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Small, shallow forest on purpose: the model runs inside the control loop, so latency matters.
    clf = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=SEED,
                                 class_weight="balanced")  # real data is heavily benign-poor
    clf.fit(Xtr, ytr)

    t0 = time.perf_counter()
    pred = clf.predict(Xte)
    per_flow_ms = (time.perf_counter() - t0) / len(Xte) * 1000
    t0 = time.perf_counter()
    clf.predict(Xte.iloc[:1])
    single_ms = (time.perf_counter() - t0) * 1000

    metrics = {
        "data_source": source, "rows": int(len(df)),
        "accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
        "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
        "batch_inference_ms_per_flow": per_flow_ms, "single_flow_inference_ms": single_ms,
        "feature_importance": dict(zip(FEATURES, map(float, clf.feature_importances_))),
    }
    for d in (MODEL_DIR, RESULTS_DIR):
        d.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "features": FEATURES}, MODEL_DIR / "rf_ddos.joblib")
    (RESULTS_DIR / "rf_metrics.json").write_text(json.dumps(metrics, indent=2))

    ConfusionMatrixDisplay(confusion_matrix(yte, pred), display_labels=["benign", "DDoS"]).plot()
    plt.title(f"RF confusion matrix - {source}"); plt.savefig(RESULTS_DIR / "rf_confusion.png", dpi=120); plt.close()
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()
                      if k != "feature_importance"}, indent=2))
    print("Saved:", MODEL_DIR / "rf_ddos.joblib")


if __name__ == "__main__":
    main()
