"""Model evaluation — benchmark test set, recent data, inference timing (Phase 7).

Computes, for the untouched benchmark test split and for the recent
evaluation dataset:

* accuracy, precision, recall, F1  (phishing = positive class, label 0)
* false positive rate (legit wrongly flagged as phishing)
* ROC-AUC
* confusion matrix + per-class precision/recall
* confusion-matrix and ROC figures (reports/figures/)
* metrics summary (reports/metrics/*.csv / *.json)

Also measures single-URL inference latency for feature extraction,
prediction and SHAP explanation separately.

Usage:
    python src/evaluation/evaluate.py [--timing-n 100]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # headless — must be set before pyplot import
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, auc, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_curve, roc_auc_score)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.shap_explainer import explain_url  # noqa: E402
from src.features.url_features import (  # noqa: E402
    FEATURE_COLUMNS, extract_features)

PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
MET_DIR = PROJECT_ROOT / "reports" / "metrics"
REPORT_PATH = MET_DIR / "evaluation_report.txt"

MODEL_PATH = MODELS_DIR / "rf_phishing.joblib"
BENCH_FEATS = PROCESSED / "features_benchmark.csv.gz"
AUG_FEATS = PROCESSED / "features_augmented.csv.gz"
SPLIT_CSV = PROCESSED / "split_assignment.csv.gz"
RECENT_FEATS = PROCESSED / "features_recent.csv.gz"
RECENT_CSV = PROCESSED / "recent_dataset.csv"

# label 0 = phishing (positive class), label 1 = legitimate.
POS_LABEL = 0


def to_phishing_binary(y: np.ndarray, p: np.ndarray):
    """Convert 0/1 labels to phishing-positive binary vectors."""
    return (y == POS_LABEL).astype(int), (p == POS_LABEL).astype(int)


def compute_metrics(y_true_bin, y_pred_bin, proba_phish) -> dict:
    """All metrics with phishing as the positive class."""
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin,
                                    labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true_bin)),
        "accuracy": float(accuracy_score(y_true_bin, y_pred_bin)),
        "precision_phishing": float(precision_score(y_true_bin, y_pred_bin, zero_division=0)),
        "recall_phishing": float(recall_score(y_true_bin, y_pred_bin, zero_division=0)),
        "f1_phishing": float(f1_score(y_true_bin, y_pred_bin, zero_division=0)),
        "fpr_legit_flagged": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "roc_auc": float(roc_auc_score(y_true_bin, proba_phish)),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "per_class": classification_report(
            y_true_bin, y_pred_bin, labels=[0, 1],
            target_names=["phishing", "legitimate"],
            digits=4, output_dict=True, zero_division=0),
    }


def plot_confusion_matrix(cm, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["pred: phishing", "pred: legitimate"])
    ax.set_yticklabels(["true: phishing", "true: legitimate"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(y_true_bin, proba_phish, path: Path, title: str) -> None:
    fpr, tpr, _ = roc_curve(y_true_bin, proba_phish)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"RF (AUC = {auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (phishing recall)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_split(name: str, X: np.ndarray, y: np.ndarray, model,
                   fig_prefix: str) -> dict:
    """Run full metric suite on one labelled set."""
    proba_all = model.predict_proba(X)          # cols follow model.classes_
    classes = list(model.classes_)
    proba_phish = proba_all[:, classes.index(POS_LABEL)]
    y_pred = model.predict(X)
    y_true_bin, y_pred_bin = to_phishing_binary(y, y_pred)

    metrics = compute_metrics(y_true_bin, y_pred_bin, proba_phish)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1])
    # Reorder to phishing-first for display: [[TP,FN],[FP,TN]]
    cm_disp = cm[[1, 0]][:, [1, 0]]
    plot_confusion_matrix(cm_disp, FIG_DIR / f"{fig_prefix}_confusion_matrix.png",
                          f"{name} — Confusion Matrix")
    plot_roc(y_true_bin, proba_phish, FIG_DIR / f"{fig_prefix}_roc_curve.png",
             f"{name} — ROC Curve")

    # flat metrics for CSV
    flat = {k: v for k, v in metrics.items() if k != "per_class"}
    flat["dataset"] = name
    return {"metrics": metrics, "flat": flat,
            "y_true_bin": y_true_bin, "y_pred_bin": y_pred_bin,
            "proba_phish": proba_phish}


def measure_timing(model, n: int, seed: int = 7) -> dict:
    """Measure per-URL latency: extraction, prediction, SHAP explanation."""
    sample = pd.read_csv(BENCH_FEATS, usecols=["url"]).sample(
        n=min(n, 200), random_state=seed)["url"].tolist()
    t_ext, t_pred, t_shap = [], [], []
    for u in sample:
        t0 = time.perf_counter(); f = extract_features(u); t1 = time.perf_counter()
        X = pd.DataFrame([f])[FEATURE_COLUMNS].to_numpy()
        model.predict_proba(X); t2 = time.perf_counter()
        explain_url(u, top_k=5); t3 = time.perf_counter()
        t_ext.append(t1 - t0); t_pred.append(t2 - t1); t_shap.append(t3 - t2)
    return {
        "n_urls": len(sample),
        "feature_extraction_ms_mean": round(float(np.mean(t_ext)) * 1000, 3),
        "prediction_ms_mean": round(float(np.mean(t_pred)) * 1000, 3),
        "shap_explanation_ms_mean": round(float(np.mean(t_shap)) * 1000, 3),
        "total_ms_mean": round(float(np.mean(t_ext) + np.mean(t_pred)
                                     + np.mean(t_shap)) * 1000, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing-n", type=int, default=100,
                        help="URLs for inference timing (default 100).")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        print("ERROR: model missing — run src/models/train_model.py",
              file=sys.stderr)
        return 1
    model = joblib.load(MODEL_PATH)
    version = "unknown"
    meta_path = MODELS_DIR / "model_metadata.json"
    if meta_path.exists():
        version = json.loads(meta_path.read_text(encoding="utf-8")).get(
            "model_version", version)
    MET_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    add = lines.append
    add("=" * 70)
    add(f"Model Evaluation Report — {version}")
    add("=" * 70)
    add("Positive class = PHISHING (label 0). Label mapping: 0=phishing, "
        "1=legitimate.")
    add("")

    flat_rows = []

    # ---------------- Benchmark test set ---------------------------------
    # Use the augmented frame when present (rf-v2.0 training data); the
    # split CSV then carries aug_id. Fall back to the v1 benchmark frame.
    split = pd.read_csv(SPLIT_CSV)
    if "aug_id" in split.columns and AUG_FEATS.exists():
        feats = pd.read_csv(AUG_FEATS)
        df = feats.merge(split[["aug_id", "split", "label"]],
                         on="aug_id", validate="1:1")
        bench_name = "Benchmark test (augmented training frame)"
    else:
        feats = pd.read_csv(BENCH_FEATS)
        df = feats.merge(split[["url", "split", "label"]], on="url",
                         validate="1:1")
        bench_name = "Benchmark test"
    test = df[df["split"] == "test"].reset_index(drop=True)
    bench = evaluate_split(bench_name, test[FEATURE_COLUMNS].to_numpy(),
                           test["label"].to_numpy(), model, "benchmark")
    bm = bench["metrics"]
    flat_rows.append(bench["flat"])

    add("-" * 70)
    add("BENCHMARK TEST SET (untouched holdout, domain-separated)")
    add("-" * 70)
    add(f"  Rows: {bm['n']}   phishing rate: {bm['tp']+bm['fn']}/{bm['n']}")
    add(f"  Accuracy            : {bm['accuracy']:.4f}")
    add(f"  Precision (phishing): {bm['precision_phishing']:.4f}")
    add(f"  Recall    (phishing): {bm['recall_phishing']:.4f}")
    add(f"  F1        (phishing): {bm['f1_phishing']:.4f}")
    add(f"  FPR (legit flagged) : {bm['fpr_legit_flagged']:.4f}")
    add(f"  ROC-AUC             : {bm['roc_auc']:.4f}")
    add(f"  Confusion [true x pred, phishing-positive]: "
        f"TP={bm['tp']} FP={bm['fp']} TN={bm['tn']} FN={bm['fn']}")
    add("")

    # ---------------- Recent dataset --------------------------------------
    recent_metrics = None
    if RECENT_FEATS.exists() and RECENT_CSV.exists():
        rfeats = pd.read_csv(RECENT_FEATS)
        rlabels = pd.read_csv(RECENT_CSV)[["url", "label"]]
        rdf = rfeats.merge(rlabels, on="url", validate="1:1")
        recent = evaluate_split("Recent dataset", rdf[FEATURE_COLUMNS].to_numpy(),
                                rdf["label"].to_numpy(), model, "recent")
        recent_metrics = recent["metrics"]
        rm = recent["metrics"]
        flat_rows.append(recent["flat"])
        add("-" * 70)
        add("RECENT DATASET (OpenPhish phishing + Tranco legit candidates)")
        add("-" * 70)
        add(f"  Rows: {rm['n']}")
        add(f"  Accuracy            : {rm['accuracy']:.4f}")
        add(f"  Precision (phishing): {rm['precision_phishing']:.4f}")
        add(f"  Recall    (phishing): {rm['recall_phishing']:.4f}")
        add(f"  F1        (phishing): {rm['f1_phishing']:.4f}")
        add(f"  FPR (legit flagged) : {rm['fpr_legit_flagged']:.4f}")
        add(f"  ROC-AUC             : {rm['roc_auc']:.4f}")
        add(f"  Confusion: TP={rm['tp']} FP={rm['fp']} TN={rm['tn']} FN={rm['fn']}")
        add("")
        add("  INTERPRETATION WARNING: benchmark legit URLs are uniformly "
            "'https://www.<domain>' with EMPTY path (has_www=1.0 and "
            "path_length=0 for 100% of them). Tranco candidates are "
            "'https://<domain>/' — different in www-prefix, trailing slash "
            "AND hostname labels. The near-total flagging is a COVARIATE "
            "SHIFT from this dataset artifact — see the shift diagnostic "
            "below and PROJECT_PROGRESS.md Phase 6/7.")
        add("")

        # ---- Covariate-shift diagnostic (documented analysis, not a
        # headline metric). Benchmark legit URLs are uniformly of the form
        # "https://www.<domain>" (has_www=1.0 AND empty path for 100% of
        # them). Tranco candidates are "https://<domain>/" — differing in
        # www-prefix, trailing slash AND hostname labels. Test variants.
        from src.features.url_features import extract_features_batch
        from urllib.parse import urlparse
        legit_urls = rdf.loc[rdf["label"] == 1, "url"].tolist()

        def www_noslash(u: str) -> str:
            p = urlparse(u)
            host = p.netloc
            if not host.startswith("www."):
                host = "www." + host
            return f"{p.scheme}://{host}"  # no path — matches benchmark form

        variants = [
            ("as collected https://d/", legit_urls),
            ("www-prefixed, slash kept", [u.replace("://", "://www.", 1)
                                          if "://www." not in u else u
                                          for u in legit_urls]),
            ("www + no path (benchmark form)", [www_noslash(u) for u in legit_urls]),
        ]
        for tag, urls in variants:
            Xv = extract_features_batch(urls)[FEATURE_COLUMNS].to_numpy()
            pv = (model.predict(Xv) == POS_LABEL).mean()
            add(f"  Shift diagnostic — legit candidates {tag}: "
                f"flagged-as-phishing rate = {pv:.4f} (n={len(urls)})")
        add("")
    else:
        add("Recent dataset not available — skipped.")
        add("")

    # ---------------- Inference timing --------------------------------------
    timing = measure_timing(model, args.timing_n)
    add("-" * 70)
    add(f"INFERENCE TIMING ({timing['n_urls']} URLs, this machine)")
    add("-" * 70)
    add(f"  Feature extraction : {timing['feature_extraction_ms_mean']} ms")
    add(f"  Model prediction   : {timing['prediction_ms_mean']} ms")
    add(f"  SHAP explanation   : {timing['shap_explanation_ms_mean']} ms")
    add(f"  TOTAL per URL      : {timing['total_ms_mean']} ms")
    add("")
    add("=" * 70)
    report = "\n".join(lines)

    REPORT_PATH.write_text(report, encoding="utf-8")
    pd.DataFrame(flat_rows).to_csv(MET_DIR / "metrics_summary.csv", index=False)
    (MET_DIR / "metrics_summary.json").write_text(
        json.dumps({"benchmark": bench["flat"],
                    "recent": recent["flat"] if recent_metrics else None,
                    "timing": timing}, indent=2), encoding="utf-8")

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(report)
    print(f"\nFigures -> {FIG_DIR}")
    print(f"Metrics -> {MET_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
