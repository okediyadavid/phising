"""Tests for the evaluation metrics module (Phase 7)."""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate import (  # noqa: E402
    compute_metrics, to_phishing_binary)


def test_to_phishing_binary():
    y = np.array([0, 1, 0, 1])
    p = np.array([0, 1, 1, 0])
    yt, yp = to_phishing_binary(y, p)
    # phishing (label 0) -> 1
    assert yt.tolist() == [1, 0, 1, 0]
    assert yp.tolist() == [1, 0, 0, 1]


def test_compute_metrics_perfect():
    yt = np.array([1, 0, 1, 0])
    yp = np.array([1, 0, 1, 0])
    proba = np.array([0.9, 0.1, 0.8, 0.2])
    m = compute_metrics(yt, yp, proba)
    assert m["accuracy"] == 1.0
    assert m["precision_phishing"] == 1.0
    assert m["recall_phishing"] == 1.0
    assert m["fpr_legit_flagged"] == 0.0
    assert m["roc_auc"] == 1.0
    assert m["tp"] == 2 and m["tn"] == 2 and m["fp"] == 0 and m["fn"] == 0


def test_compute_metrics_all_flagged():
    """Degenerate case: everything predicted phishing.

    yt uses phishing-positive encoding: [1 phish, 3 legit]. All predicted
    phishing -> TP=1, FP=3 -> precision = 1/4 = 0.25, FPR = 1.0.
    """
    yt = np.array([1, 0, 0, 0])
    yp = np.array([1, 1, 1, 1])
    proba = np.array([0.9, 0.8, 0.7, 0.6])
    m = compute_metrics(yt, yp, proba)
    assert m["fpr_legit_flagged"] == 1.0
    assert m["recall_phishing"] == 1.0
    assert m["precision_phishing"] == pytest.approx(0.25)
    assert m["tp"] == 1 and m["fp"] == 3 and m["tn"] == 0 and m["fn"] == 0


def test_metrics_keys():
    yt = np.array([1, 0]); yp = np.array([1, 0]); proba = np.array([0.9, 0.1])
    m = compute_metrics(yt, yp, proba)
    for k in ["n", "accuracy", "precision_phishing", "recall_phishing",
              "f1_phishing", "fpr_legit_flagged", "roc_auc",
              "tp", "fp", "tn", "fn", "per_class"]:
        assert k in m
