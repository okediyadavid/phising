"""Train and tune the Random Forest phishing classifier (Phase 5).

Pipeline:

1. Load cached feature matrix (``data/processed/features_benchmark.csv.gz``)
   and labels/domain info from ``phiusiil_cleaned.csv`` (merged on ``url``).
2. Split 80/20 **by domain group** (``GroupShuffleSplit``) so no domain
   appears in both train and test — prevents domain-level leakage. A small
   deterministic seed search picks the first split whose phishing rate is
   within tolerance of the overall rate (stratification approximation).
3. ``GridSearchCV`` (3-fold, scoring=roc_auc, ``n_jobs=-1``) tunes:
   ``n_estimators``, ``max_depth``, ``min_samples_split``,
   ``min_samples_leaf``, ``max_features``, ``class_weight``.
   The test set is NEVER used for tuning.
4. Refit the best estimator on the full training split, save with joblib.
5. Save metadata JSON (feature order, seed, split method, best params,
   CV summary, label mapping, version/date) and reports.

Outputs:
    models/rf_phishing.joblib          — fitted RandomForestClassifier
    models/model_metadata.json         — reproducibility metadata
    data/processed/split_assignment.csv.gz — url -> train/test mapping
    reports/metrics/tuning_results.csv — full CV results
    reports/metrics/training_report.txt

Usage:
    python src/models/train_model.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, GridSearchCV

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_features import FEATURE_COLUMNS  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED / "phiusiil_cleaned.csv"
AUG_CSV = PROCESSED / "phiusiil_augmented.csv"
FEATURES_CSV = PROCESSED / "features_benchmark.csv.gz"
FEATURES_AUG_CSV = PROCESSED / "features_augmented.csv.gz"
SPLIT_CSV = PROCESSED / "split_assignment.csv.gz"
MODELS_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
MODEL_PATH = MODELS_DIR / "rf_phishing.joblib"
META_PATH = MODELS_DIR / "model_metadata.json"
TUNING_CSV = METRICS_DIR / "tuning_results.csv"
REPORT_PATH = METRICS_DIR / "training_report.txt"

RANDOM_STATE = 42
TEST_SIZE = 0.2
# Accept a test split whose phishing rate is within this absolute tolerance
# of the overall phishing rate (approximate stratification for group split).
STRATIFY_TOLERANCE = 0.005
SEED_CANDIDATES = list(range(RANDOM_STATE, RANDOM_STATE + 20))

LABEL_MAP = {0: "phishing", 1: "legitimate"}
VERSION_MAP = {"benchmark": "rf-v1.0", "augmented": "rf-v2.0"}

# Reasonable grid for local hardware — 16 combos x 3-fold CV.
PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [None, 20],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
    "max_features": ["sqrt"],
    "class_weight": [None, "balanced_subsample"],
}


def load_training_frame(dataset: str = "benchmark") -> pd.DataFrame:
    """Merge features with labels and domain.

    benchmark : features_benchmark.csv.gz + phiusiil_cleaned.csv, merge on url
    augmented : features_augmented.csv.gz  + phiusiil_augmented.csv, merge on aug_id
    """
    if dataset == "augmented":
        feats = pd.read_csv(FEATURES_AUG_CSV)
        # Drop the labels' 'url' column — feats already has one; merging on
        # aug_id would otherwise suffix them url_x/url_y.
        labels = pd.read_csv(AUG_CSV,
                             usecols=["aug_id", "label", "domain", "variant"])
        df = feats.merge(labels, on="aug_id", how="left", validate="1:1")
        key = "aug_id"
    else:
        feats = pd.read_csv(FEATURES_CSV)
        clean = pd.read_csv(CLEAN_CSV, usecols=["URL", "Domain", "label"])
        clean = clean.rename(columns={"URL": "url", "Domain": "domain"})
        df = feats.merge(clean, on="url", how="left", validate="one_to_one")
        key = "url"
    if df["label"].isna().any():
        raise RuntimeError("Feature/label merge failed — missing labels.")
    df.attrs["merge_key"] = key
    return df


def domain_aware_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """80/20 split by domain group with approximate stratification."""
    groups = df["domain"].fillna("").astype(str).to_numpy()
    y = df["label"].to_numpy()
    overall_phish = float((y == 0).mean())

    # Try candidate seeds; keep the first whose test phishing rate is within
    # tolerance. If none qualifies, keep the LAST tried split and flag it.
    fallback = None
    chosen = None
    met_tolerance = False
    for seed in SEED_CANDIDATES:
        tr_idx, te_idx = next(GroupShuffleSplit(
            n_splits=1, test_size=TEST_SIZE, random_state=seed
        ).split(df, y, groups))
        te_phish = float((y[te_idx] == 0).mean())
        fallback = (seed, tr_idx, te_idx, te_phish)
        if abs(te_phish - overall_phish) <= STRATIFY_TOLERANCE:
            chosen = fallback
            met_tolerance = True
            break

    if chosen is None:
        chosen = fallback
        print("WARNING: no seed met stratification tolerance; "
              "using the last candidate split.")

    seed, tr_idx, te_idx, te_phish = chosen
    train = df.iloc[tr_idx].reset_index(drop=True)
    test = df.iloc[te_idx].reset_index(drop=True)

    # Verify zero domain overlap between splits.
    overlap = set(train["domain"]) & set(test["domain"])
    info = {
        "method": "GroupShuffleSplit by Domain",
        "seed": int(seed),
        "test_size": TEST_SIZE,
        "overall_phishing_rate": round(overall_phish, 5),
        "test_phishing_rate": round(te_phish, 5),
        "train_rows": len(train), "test_rows": len(test),
        "train_phishing_rate": round(float((train["label"] == 0).mean()), 5),
        "stratification_tolerance_met": met_tolerance,
        "domain_overlap_count": len(overlap),
    }
    return train, test, info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="Smaller grid for a smoke run (not for final model).")
    parser.add_argument("--dataset", choices=["benchmark", "augmented"],
                        default="benchmark",
                        help="Training frame: 'benchmark' (cleaned PhiUSIIL) "
                             "or 'augmented' (legit URL-form variants, rf-v2.0).")
    args = parser.parse_args()

    feats_path = FEATURES_AUG_CSV if args.dataset == "augmented" else FEATURES_CSV
    if not feats_path.exists():
        print(f"ERROR: feature matrix missing at {feats_path}. "
              "Run src/models/prepare_features.py first.", file=sys.stderr)
        return 1

    df = load_training_frame(args.dataset)
    version = VERSION_MAP[args.dataset]
    merge_key = df.attrs.get("merge_key", "url")
    print(f"Loaded {len(df)} rows x {len(FEATURE_COLUMNS)} features")

    train, test, split_info = domain_aware_split(df)
    print(f"Split: {split_info['train_rows']} train / {split_info['test_rows']} test "
          f"(seed={split_info['seed']}, domain overlap={split_info['domain_overlap_count']})")

    X_train = train[FEATURE_COLUMNS].to_numpy()
    y_train = train["label"].to_numpy()
    X_test = test[FEATURE_COLUMNS].to_numpy()   # kept untouched until Phase 7
    y_test = test["label"].to_numpy()

    grid = {"n_estimators": [50], "max_depth": [10], "min_samples_split": [2],
            "min_samples_leaf": [1], "max_features": ["sqrt"],
            "class_weight": [None]} if args.quick else PARAM_GRID

    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    gscv = GridSearchCV(rf, grid, scoring="roc_auc", cv=3, n_jobs=-1,
                        verbose=1, return_train_score=False)

    t0 = time.time()
    print(f"GridSearchCV: {len(grid['n_estimators'])*len(grid['max_depth'])*len(grid['min_samples_split'])*len(grid['min_samples_leaf'])*len(grid['max_features'])*len(grid['class_weight'])} combos x 3 folds")
    gscv.fit(X_train, y_train)
    fit_seconds = time.time() - t0
    print(f"Tuning finished in {fit_seconds:.0f}s — best: {gscv.best_params_} "
          f"(CV roc_auc={gscv.best_score_:.4f})")

    # Save CV results
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    cv_df = pd.DataFrame(gscv.cv_results_)
    cv_df["fit_seconds_total"] = round(fit_seconds, 1)
    cv_df.to_csv(TUNING_CSV, index=False)

    # Refit best on full training split
    best = gscv.best_estimator_
    t1 = time.time()
    best.fit(X_train, y_train)
    refit_seconds = time.time() - t1

    # Sanity: train-set ROC-AUC (NOT test — test is Phase 7)
    train_auc = roc_auc_score(y_train, best.predict_proba(X_train)[:, 1])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)

    # Persist split assignment for Phase-7 evaluation reproducibility
    assign = pd.DataFrame({
        merge_key: pd.concat([train[merge_key], test[merge_key]],
                             ignore_index=True),
        "url": pd.concat([train["url"], test["url"]], ignore_index=True),
        "split": (["train"] * len(train)) + (["test"] * len(test)),
        "label": pd.concat([train["label"], test["label"]], ignore_index=True),
    })
    if merge_key != "aug_id":
        assign = assign.drop(columns=[merge_key])
    assign.to_csv(SPLIT_CSV, index=False, compression="gzip")

    metadata = {
        "model_version": version,
        "trained_at": date.today().isoformat(),
        "algorithm": "RandomForestClassifier",
        "n_features": len(FEATURE_COLUMNS),
        "feature_columns": FEATURE_COLUMNS,
        "label_mapping": {str(k): v for k, v in LABEL_MAP.items()},
        "positive_class": "phishing",
        "random_state": RANDOM_STATE,
        "split": split_info,
        "best_params": gscv.best_params_,
        "cv": {"folds": 3, "scoring": "roc_auc",
               "best_cv_score": round(float(gscv.best_score_), 5)},
        "train_roc_auc": round(float(train_auc), 5),
        "timing": {"grid_search_seconds": round(fit_seconds, 1),
                   "final_refit_seconds": round(refit_seconds, 1)},
        "dataset": ("PhiUSIIL (UCI 967) augmented: legit URL-form variants "
                    "(www/slash) added; URL-text features only"
                    if args.dataset == "augmented" else
                    "PhiUSIIL (UCI 967), cleaned; URL-text features only"),
        "training_dataset": args.dataset,
    }
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report = f"""{'='*70}
Random Forest Training Report — {version} ({args.dataset})
{'='*70}
Dataset          : {len(df)} rows, {len(FEATURE_COLUMNS)} URL-text features
Split            : {split_info['method']} (seed={split_info['seed']})
                   train={split_info['train_rows']}  test={split_info['test_rows']} (untouched)
                   test phishing rate={split_info['test_phishing_rate']}
                   domain overlap between splits: {split_info['domain_overlap_count']}
Tuning           : GridSearchCV, 3-fold, scoring=roc_auc, n_jobs=-1
Best params      : {gscv.best_params_}
Best CV ROC-AUC  : {gscv.best_score_:.4f}
Train ROC-AUC    : {train_auc:.4f}  (train only — test eval is Phase 7)
Timing           : grid search {fit_seconds:.0f}s, final refit {refit_seconds:.1f}s
Saved            : {MODEL_PATH}
Metadata         : {META_PATH}
Split assignment : {SPLIT_CSV}
CV results       : {TUNING_CSV}
{'='*70}
"""
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
