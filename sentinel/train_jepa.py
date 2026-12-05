"""Idea 1 - Close the CICDDoS2019 -> testbed gap with a self-supervised Flow-JEPA encoder.

Problem: the Random Forest is trained on CICDDoS2019 flows but runs on OpenFlow counters from the
testbed, which look different (live confidence was only about 0.52). Labels exist only for CIC.

Approach:
  1. Pretrain Flow-JEPA (no labels) on CIC windows AND unlabelled testbed windows, so the encoder
     learns what testbed traffic looks like.
  2. Train a linear probe (logistic regression) on top, using CIC labels only.
  3. Optional few-shot: add a handful of labelled testbed windows to the probe.
  4. Evaluate on held-out testbed windows against the shipped Random Forest.

Ablations (so the gain can be attributed): JEPA pretrained on CIC only, the same probe on raw
windows (no pretraining), and a Random Forest retrained on poll-replayed CIC snapshots.

Testbed data: results/flow_traces.jsonl when recorded (SENTINEL_RECORD_TRACES=1), otherwise the
simulator in sentinel/flow_seq.py. The data source is written into the results file.

Usage:  .venv/bin/python -m sentinel.train_jepa [--epochs 20] [--few-shot 50]
"""
import argparse
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, MODEL_DIR, RESULTS_DIR, SEED
from . import flow_seq as fs
from .jepa import FlowJEPA


def metrics(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    neg = y == 0
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred), "f1": f1_score(y, pred),
        "false_positive_rate": float(pred[neg].mean()) if neg.any() else None,
        "auroc": roc_auc_score(y, p),
        "mean_attack_confidence": float(p[y == 1].mean()),
        "mean_benign_confidence": float(p[neg].mean()),
    }


def probe(Z, y, w=None):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))
    clf.fit(Z, y, logisticregression__sample_weight=w)
    return clf


def flat(X, M):
    return np.concatenate([X.reshape(len(X), -1), M.astype(np.float32)], 1)


def few_shot_set(y, n, rng):
    """Indices of n/2 attack + n/2 benign windows."""
    a, b = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(a, n // 2, replace=False), rng.choice(b, n - n // 2, replace=False)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--few-shot", type=int, default=50, help="labelled testbed windows for the probe")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(SEED)

    # ---------------- data
    cic = fs.load_cic_flows()
    tr_df, te_df = train_test_split(cic, test_size=0.2, stratify=cic["attack_type"], random_state=SEED)
    Xc, Mc = fs.cic_windows(tr_df, seed=SEED)
    yc = tr_df["label"].to_numpy()
    Xct, Mct = fs.cic_windows(te_df, seed=SEED + 1)
    yct = te_df["label"].to_numpy()

    Xt, Mt, yt, tb_source = fs.testbed_windows(seed=SEED)
    idx_u, idx_te = train_test_split(np.arange(len(yt)), test_size=0.4, stratify=yt, random_state=SEED)
    print(f"CIC windows: train {len(yc)}, test {len(yct)} | testbed ({tb_source}): "
          f"unlabelled {len(idx_u)}, test {len(idx_te)}")

    # ---------------- pretraining
    print("Pretraining Flow-JEPA on CIC only ...")
    jepa_cic = FlowJEPA(seed=SEED).fit(Xc, Mc, epochs=args.epochs)
    print("Pretraining Flow-JEPA on CIC + unlabelled testbed ...")
    reps = max(1, len(yc) // len(idx_u))                       # balance the two domains
    Xmix = np.concatenate([Xc, np.repeat(Xt[idx_u], reps, 0)])
    Mmix = np.concatenate([Mc, np.repeat(Mt[idx_u], reps, 0)])
    jepa_mix = FlowJEPA(seed=SEED).fit(Xmix, Mmix, epochs=args.epochs)

    # ---------------- models to compare
    fs_idx = few_shot_set(yt[idx_u], args.few_shot, rng)
    fs_X, fs_M, fs_y = Xt[idx_u][fs_idx], Mt[idx_u][fs_idx], yt[idx_u][fs_idx]
    fs_w = len(yc) / (5 * args.few_shot)                       # few-shot windows weigh 20% in total

    shipped = joblib.load(MODEL_DIR / "rf_ddos.joblib")
    rf_replayed = RandomForestClassifier(n_estimators=50, max_depth=12, n_jobs=-1, random_state=SEED,
                                         class_weight="balanced").fit(fs.last_snapshot(Xc, Mc), yc)

    def rf_shipped(X, M):
        return shipped["model"].predict_proba(fs.last_snapshot(X, M)[shipped["features"]])[:, 1]

    models = {"Random Forest (shipped, CIC flows)": rf_shipped,
              "Random Forest (retrained, poll-replayed CIC)":
                  lambda X, M: rf_replayed.predict_proba(fs.last_snapshot(X, M))[:, 1]}
    raw_probe = probe(flat(Xc, Mc), yc)
    models["Linear probe on raw windows (no pretraining)"] = lambda X, M: raw_probe.predict_proba(flat(X, M))[:, 1]
    p_cic = probe(jepa_cic.embed(Xc, Mc), yc)
    models["Flow-JEPA, pretrained on CIC only"] = lambda X, M: p_cic.predict_proba(jepa_cic.embed(X, M))[:, 1]
    Zc_mix = jepa_mix.embed(Xc, Mc)
    p_mix = probe(Zc_mix, yc)
    models["Flow-JEPA, pretrained on CIC + testbed (unlabelled)"] = lambda X, M: p_mix.predict_proba(jepa_mix.embed(X, M))[:, 1]
    p_few = probe(np.concatenate([Zc_mix, jepa_mix.embed(fs_X, fs_M)]), np.concatenate([yc, fs_y]),
                  np.concatenate([np.ones(len(yc)), np.full(len(fs_y), fs_w)]))
    few_name = f"Flow-JEPA, CIC + testbed, + {args.few_shot} labelled testbed windows"
    models[few_name] = lambda X, M: p_few.predict_proba(jepa_mix.embed(X, M))[:, 1]
    raw_few = probe(np.concatenate([flat(Xc, Mc), flat(fs_X, fs_M)]), np.concatenate([yc, fs_y]),
                    np.concatenate([np.ones(len(yc)), np.full(len(fs_y), fs_w)]))
    models[f"Linear probe on raw windows, CIC + {args.few_shot} labelled testbed windows"] = \
        lambda X, M: raw_few.predict_proba(flat(X, M))[:, 1]

    # ---------------- evaluation
    Xte, Mte, yte = Xt[idx_te], Mt[idx_te], yt[idx_te]
    results = {"testbed_data": tb_source, "window_polls": fs.K, "poll_seconds": fs.POLL_S,
               "n_cic_train": int(len(yc)), "n_cic_test": int(len(yct)),
               "n_testbed_unlabelled": int(len(idx_u)), "n_testbed_test": int(len(idx_te)),
               "few_shot_labels": args.few_shot, "epochs": args.epochs,
               "pretrain_loss": {"cic_only": jepa_cic.history, "cic_plus_testbed": jepa_mix.history},
               "testbed": {}, "cic_test": {}, "testbed_by_polls_seen": {}}
    for name, f in models.items():
        results["testbed"][name] = metrics(yte, f(Xte, Mte))
        results["cic_test"][name] = metrics(yct, f(Xct, Mct))
        by = {}
        for n in range(1, fs.K + 1):
            Xn, Mn = fs.truncate(Xte, Mte, n)
            by[n] = metrics(yte, f(Xn, Mn))
        results["testbed_by_polls_seen"][name] = by

    # ---------------- label efficiency: same few testbed labels, with and without pretraining
    print("\nLabel efficiency (testbed labels only, 5 random draws each) ...")
    Zte = jepa_mix.embed(Xte, Mte)
    Zu = jepa_mix.embed(Xt[idx_u], Mt[idx_u])
    Fu, Fte = flat(Xt[idx_u], Mt[idx_u]), flat(Xte, Mte)
    Su, Ste = fs.last_snapshot(Xt[idx_u], Mt[idx_u]), fs.last_snapshot(Xte, Mte)
    curve = {}
    for n_lab in (10, 20, 50, 100, 200, 500):
        rows = {"Flow-JEPA probe": [], "Raw-window probe": [], "Random Forest": []}
        for rep in range(5):
            sel = few_shot_set(yt[idx_u], n_lab, np.random.default_rng(1000 * n_lab + rep))
            ys = yt[idx_u][sel]
            rows["Flow-JEPA probe"].append(metrics(yte, probe(Zu[sel], ys).predict_proba(Zte)[:, 1]))
            rows["Raw-window probe"].append(metrics(yte, probe(Fu[sel], ys).predict_proba(Fte)[:, 1]))
            rf = RandomForestClassifier(n_estimators=50, max_depth=12, random_state=rep).fit(Su.iloc[sel], ys)
            rows["Random Forest"].append(metrics(yte, rf.predict_proba(Ste)[:, 1]))
        curve[n_lab] = {k: {m: {"mean": float(np.mean([r[m] for r in v])), "std": float(np.std([r[m] for r in v]))}
                            for m in ("f1", "auroc", "false_positive_rate", "recall")} for k, v in rows.items()}
        print(f"  {n_lab:4d} labels: " + "  ".join(f"{k} F1 {curve[n_lab][k]['f1']['mean']:.3f}" for k in rows))
    results["label_efficiency"] = curve

    print("\nTestbed (held out):")
    print(f"  {'model':66s} {'F1':>6s} {'recall':>7s} {'FPR':>6s} {'AUROC':>6s} {'conf(atk)':>9s}")
    for name, m in results["testbed"].items():
        print(f"  {name:66s} {m['f1']:6.3f} {m['recall']:7.3f} {m['false_positive_rate']:6.3f} "
              f"{m['auroc']:6.3f} {m['mean_attack_confidence']:9.3f}")

    # ---------------- save
    RESULTS_DIR.mkdir(exist_ok=True); MODEL_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "jepa_metrics.json").write_text(json.dumps(results, indent=2))
    jepa_mix.save(MODEL_DIR / "jepa_flow.pt", window_polls=fs.K, poll_seconds=fs.POLL_S)
    joblib.dump({"probe": p_few, "features": fs.STEP_FEATURES, "window_polls": fs.K},
                MODEL_DIR / "jepa_probe.joblib")
    plot(results, few_name)
    print(f"\nSaved results/jepa_metrics.json, results/jepa_domain_shift.png, models/jepa_flow.pt")


def plot(results, few_name):
    names = list(results["testbed"])
    short = ["RF shipped", "RF replayed CIC", "Probe raw", "JEPA CIC", "JEPA CIC+testbed",
             "JEPA +few-shot", "Probe raw +few-shot"]
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 4.8))
    x = np.arange(len(names)); w = 0.27
    for i, (key, lab) in enumerate([("f1", "F1"), ("false_positive_rate", "False positive rate"),
                                    ("mean_attack_confidence", "Mean confidence on attacks")]):
        a1.bar(x + (i - 1) * w, [results["testbed"][n][key] for n in names], w, label=lab)
    a1.set_xticks(x, short, rotation=20, ha="right"); a1.set_ylim(0, 1.05)
    a1.set_title(f"Held-out testbed windows ({results['testbed_data']})", fontsize=10); a1.legend(fontsize=8)
    for n, s in zip(names, short):
        by = results["testbed_by_polls_seen"][n]
        a2.plot(list(map(int, by)), [by[k]["f1"] for k in by], marker="o", label=s)
    a2.set_xlabel("polls seen (2 s each)"); a2.set_ylabel("F1"); a2.set_xticks(range(1, fs.K + 1))
    a2.set_title("How early can each model decide?", fontsize=10); a2.legend(fontsize=7); a2.set_ylim(0, 1.05)
    curve = results["label_efficiency"]
    ns = list(curve)
    for k in curve[ns[0]]:
        mean = np.array([curve[n][k]["f1"]["mean"] for n in ns]); std = np.array([curve[n][k]["f1"]["std"] for n in ns])
        a3.plot(ns, mean, marker="o", label=k); a3.fill_between(ns, mean - std, mean + std, alpha=0.15)
    a3.set_xscale("log"); a3.set_xlabel("labelled testbed windows"); a3.set_ylabel("F1 (mean of 5 draws)")
    a3.set_title("Label efficiency on the testbed", fontsize=10); a3.legend(fontsize=8); a3.set_ylim(0, 1.05)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "jepa_domain_shift.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
