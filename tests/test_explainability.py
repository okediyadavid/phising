"""Tests for SHAP explainability (Phase 6)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.shap_explainer import (  # noqa: E402
    FEATURE_DESCRIPTIONS,
    explain_feature_row,
    explain_url,
    explanation_additivity_check,
)
from src.features.url_features import FEATURE_COLUMNS, extract_features  # noqa: E402

PHISH_URL = "https://www.paypa1-secure-login.xyz/verify?account=1234"
LEGIT_TRAIN_URL = "https://www.deanhume.com"  # legit in benchmark test dist.


@pytest.fixture(scope="module")
def phish_explanation():
    return explain_url(PHISH_URL)


def test_explanation_schema(phish_explanation):
    r = phish_explanation
    for key in ["prediction", "predicted_label", "probabilities",
                "predicted_class_probability", "base_rate_expected_value",
                "contributions", "explanation_seconds", "note"]:
        assert key in r
    assert r["predicted_label"] in ("phishing", "legitimate")
    assert set(r["probabilities"].keys()) == {"0", "1"}
    assert 0.0 <= r["predicted_class_probability"] <= 1.0


def test_contributions_structure(phish_explanation):
    r = phish_explanation
    assert len(r["contributions"]) > 0
    for c in r["contributions"]:
        assert c["feature"] in FEATURE_COLUMNS
        assert c["feature"] in FEATURE_DESCRIPTIONS
        assert c["direction"] in ("toward", "away from")
        assert c["pushes_toward"] == r["predicted_label"]
        # sign consistency: positive shap -> toward, negative -> away
        assert (c["shap_value"] > 0) == (c["direction"] == "toward") or c["shap_value"] == 0


def test_additivity(phish_explanation):
    """base_rate + sum(SHAP) must reconstruct the predicted probability."""
    a = explanation_additivity_check(PHISH_URL)
    assert a["abs_error"] < 1e-6


def test_explanation_matches_prediction(phish_explanation):
    """The explained class must equal the model's actual prediction."""
    label_map = {0: "phishing", 1: "legitimate"}
    assert phish_explanation["predicted_label"] == label_map[
        phish_explanation["prediction"]]


def test_multiple_urls(phish_explanation):
    """Explain several URLs of both classes; all must return valid results."""
    urls = [PHISH_URL, LEGIT_TRAIN_URL,
            "http://192.168.1.1:8080/admin", "example.com/path?a=1&b=2"]
    for u in urls:
        r = explain_url(u, top_k=5)
        assert r["prediction"] in (0, 1)
        assert len(r["contributions"]) <= 5
        assert explanation_additivity_check(u)["abs_error"] < 1e-6


def test_explain_feature_row_direct():
    feats = extract_features(PHISH_URL)
    r = explain_feature_row(feats, top_k=3)
    assert len(r["contributions"]) == 3
    assert r["prediction"] in (0, 1)


def test_explanation_time_recorded(phish_explanation):
    assert phish_explanation["explanation_seconds"] > 0
    assert phish_explanation["explanation_seconds"] < 10  # sanity bound
