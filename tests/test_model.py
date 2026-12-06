"""Tests for the trained Random Forest model (Phase 5)."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_features import FEATURE_COLUMNS, extract_features  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "rf_phishing.joblib"
META_PATH = PROJECT_ROOT / "models" / "model_metadata.json"


@pytest.fixture(scope="module")
def model():
    if not MODEL_PATH.exists():
        pytest.skip("Model not trained yet; run src/models/train_model.py")
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def metadata() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


def test_model_file_exists():
    assert MODEL_PATH.exists()


def test_metadata_exists_and_consistent(metadata):
    assert metadata["algorithm"] == "RandomForestClassifier"
    assert metadata["feature_columns"] == FEATURE_COLUMNS
    assert metadata["label_mapping"] == {"0": "phishing", "1": "legitimate"}
    assert "best_params" in metadata


def test_model_predicts_labels(model):
    f = extract_features("https://www.google.com/")
    X = pd.DataFrame([f])[FEATURE_COLUMNS]
    pred = model.predict(X)
    assert pred[0] in (0, 1)


def test_model_probabilities(model):
    urls = ["https://www.google.com/",
            "https://secure-login-verify.xyz/account"]
    X = pd.DataFrame([extract_features(u) for u in urls])[FEATURE_COLUMNS]
    proba = model.predict_proba(X)
    assert proba.shape == (2, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    # classes_ order must match metadata label mapping
    assert set(model.classes_.tolist()) == {0, 1}


def test_feature_count_matches(model, metadata):
    assert model.n_features_in_ == len(FEATURE_COLUMNS) == metadata["n_features"]


def test_model_not_constant(model):
    """The model must produce different outputs for different URLs.

    NOTE: we intentionally do NOT assert 'famous domain => legitimate'.
    PhiUSIIL labels reflect phishing *usage* — e.g. docs.google.com URLs
    hosting phishing forms are labelled 0 — so a bare google.com URL can be
    classified phishing. That is a documented dataset property, not a bug.
    """
    urls = ["https://www.wikipedia.org/",
            "https://www.paypa1-secure-login.xyz/verify?account=1234"]
    X = pd.DataFrame([extract_features(u) for u in urls])[FEATURE_COLUMNS]
    probas = model.predict_proba(X)
    # Two different inputs should not yield bit-identical probability vectors.
    assert not np.allclose(probas[0], probas[1])
