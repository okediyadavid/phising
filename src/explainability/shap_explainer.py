"""SHAP explainability for the Random Forest phishing classifier (Phase 6).

Uses ``shap.TreeExplainer`` — exact Shapley values for tree ensembles, no
sampling approximation and no background dataset required.

Explanation semantics (important for correct interpretation):

* ``shap.TreeExplainer(model).shap_values(X)`` returns an array of shape
  ``(n_samples, n_features, n_classes)`` — SHAP values are computed for each
  class probability.
* We explain the probability of the **predicted class**: if the model
  predicts phishing (0) we report contributions toward P(phishing); if it
  predicts legitimate (1), contributions toward P(legitimate).
* A **positive** SHAP value pushes the prediction toward that class;
  a **negative** value pushes away from it.
* ``expected_value`` is the base rate (average prediction over the training
  data): P(phishing) ≈ 0.428, P(legitimate) ≈ 0.572.

These explanations describe *the model's reasoning*, not verified security
facts — surfaced to users in the app (Phase 8).

Usage:
    from src.explainability.shap_explainer import explain_url
    result = explain_url("https://example.com")
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_features import FEATURE_COLUMNS, extract_features  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "rf_phishing.joblib"
META_PATH = PROJECT_ROOT / "models" / "model_metadata.json"

LABEL_MAP = {0: "phishing", 1: "legitimate"}

# Plain-language description of each feature for end-user explanations.
FEATURE_DESCRIPTIONS = {
    "url_length": "Overall URL length",
    "num_dots": "Number of dots (.) in the URL",
    "num_hyphens": "Number of hyphens (-) in the URL",
    "num_underscores": "Number of underscores (_) in the URL",
    "num_slashes": "Number of slashes (/) in the URL",
    "num_question_marks": "Number of question marks (?)",
    "num_equals": "Number of equals signs (=)",
    "num_ampersands": "Number of ampersands (&)",
    "num_at_signs": "Number of at signs (@)",
    "num_percent": "Number of percent signs (%) — percent-encoding",
    "num_digits": "Number of digits in the URL",
    "digit_ratio": "Proportion of digits in the URL",
    "letter_count": "Number of letters in the URL",
    "letter_ratio": "Proportion of letters in the URL",
    "num_special_chars": "Number of special characters",
    "is_https": "Whether the URL uses HTTPS",
    "has_port": "Whether a non-standard port is present",
    "has_userinfo": "Whether user:password@ appears before the host",
    "has_www": "Whether the hostname starts with 'www.'",
    "hostname_length": "Length of the domain name",
    "num_hostname_labels": "Number of dot-separated parts in the domain",
    "num_subdomains": "Number of subdomains",
    "tld_length": "Length of the top-level domain",
    "is_ip_host": "Whether the host is an IP address instead of a domain name",
    "path_length": "Length of the URL path",
    "path_depth": "Depth of the URL path",
    "query_length": "Length of the query string",
    "num_params": "Number of URL parameters",
    "fragment_length": "Length of the #fragment",
    "longest_hostname_label": "Length of the longest domain label",
    "longest_path_segment": "Length of the longest path segment",
    "hostname_digit_ratio": "Proportion of digits in the domain name",
}

_MODEL = None
_EXPLAINER = None
_META = None


def _load() -> tuple:
    """Lazy-load model, metadata and SHAP explainer (once per process)."""
    global _MODEL, _EXPLAINER, _META
    if _MODEL is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run "
                "src/models/train_model.py first."
            )
        _MODEL = joblib.load(MODEL_PATH)
        _EXPLAINER = shap.TreeExplainer(_MODEL)
        _META = __import__("json").loads(META_PATH.read_text(encoding="utf-8"))
    return _MODEL, _EXPLAINER, _META


def explain_feature_row(row: dict | pd.Series | np.ndarray,
                        top_k: int = 10) -> dict:
    """Explain the prediction for one feature vector.

    Parameters
    ----------
    row : dict / pd.Series / np.ndarray
        Feature values keyed by FEATURE_COLUMNS names (or positional array).
    top_k : int
        Number of top contributing features to return.

    Returns
    -------
    dict with prediction, probabilities, contributions and timing.
    """
    model, explainer, meta = _load()

    if isinstance(row, np.ndarray):
        X = row.reshape(1, -1)
        feature_values = dict(zip(FEATURE_COLUMNS, row))
    else:
        feature_values = dict(row)
        X = pd.DataFrame([feature_values])[FEATURE_COLUMNS].to_numpy()

    t0 = time.time()
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    pred_idx = classes.index(pred)

    # SHAP values: (1, n_features, n_classes) for this RF/sklearn version.
    sv = explainer.shap_values(X)  # ndarray (n, features, classes)
    if isinstance(sv, list):  # older shap returns list per class
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    if sv.ndim == 3:
        contrib = sv[0, :, pred_idx]
    else:  # (features,) fallback
        contrib = sv.reshape(-1)[:, pred_idx] if sv.ndim == 2 else sv

    expected = np.asarray(explainer.expected_value, dtype=float)
    base_rate = float(expected[pred_idx]) if expected.ndim else float(expected)

    elapsed = time.time() - t0

    # Rank features by absolute contribution to the predicted class.
    order = np.argsort(-np.abs(contrib))[:top_k]
    contributions = []
    for i in order:
        name = FEATURE_COLUMNS[i]
        val = feature_values.get(name, X[0, i])
        c = float(contrib[i])
        contributions.append({
            "feature": name,
            "description": FEATURE_DESCRIPTIONS.get(name, name),
            "feature_value": float(val),
            "shap_value": round(c, 6),
            "direction": "toward" if c > 0 else "away from",
            "pushes_toward": LABEL_MAP[pred],
        })

    return {
        "prediction": pred,
        "predicted_label": LABEL_MAP[pred],
        "probabilities": {str(int(c)): round(float(p), 6)
                          for c, p in zip(classes, proba)},
        "predicted_class_probability": round(float(proba[pred_idx]), 6),
        "base_rate_expected_value": round(base_rate, 6),
        "contributions": contributions,
        "explanation_seconds": round(elapsed, 4),
        "model_version": meta.get("model_version") if meta else None,
        "note": ("SHAP values explain the model's reasoning for this "
                 "prediction — they are not proof that the URL is safe "
                 "or malicious."),
    }


def explain_url(url: str, top_k: int = 10) -> dict:
    """Convenience wrapper: extract features then explain."""
    return explain_feature_row(extract_features(url), top_k=top_k)


def explanation_additivity_check(url: str) -> dict:
    """Verify SHAP additivity: base_rate + sum(contrib) ≈ predicted proba.

    Used by tests to confirm explanations correspond to the real prediction.
    """
    model, explainer, _ = _load()
    feats = extract_features(url)
    X = pd.DataFrame([feats])[FEATURE_COLUMNS].to_numpy()
    pred = int(model.predict(X)[0])
    classes = list(model.classes_)
    pred_idx = classes.index(pred)
    proba = float(model.predict_proba(X)[0][pred_idx])

    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = np.stack(sv, axis=-1)
    sv = np.asarray(sv)
    contrib = sv[0, :, pred_idx] if sv.ndim == 3 else sv[:, pred_idx]
    expected = np.asarray(explainer.expected_value, dtype=float)
    base = float(expected[pred_idx]) if expected.ndim else float(expected)
    reconstructed = base + float(contrib.sum())
    return {
        "predicted_proba": proba,
        "base_rate": base,
        "sum_shap": float(contrib.sum()),
        "reconstructed": reconstructed,
        "abs_error": abs(reconstructed - proba),
    }
