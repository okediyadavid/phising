"""Tests for the URL feature extractor (Phase 4)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_features import (  # noqa: E402
    FEATURE_COLUMNS,
    extract_features,
    extract_features_batch,
    is_ip_host,
    normalise_url,
    validate_url_input,
)


# ---------- schema ----------

def test_feature_columns_count():
    assert len(FEATURE_COLUMNS) == 32
    assert len(set(FEATURE_COLUMNS)) == 32  # no duplicates


def test_extract_returns_full_schema():
    f = extract_features("https://example.com/path?a=1")
    assert list(f.keys()) == FEATURE_COLUMNS
    assert all(np.isfinite(v) for v in f.values())


def test_batch_schema_and_order():
    df = extract_features_batch(["https://a.com", "http://b.org/x?y=1"])
    assert list(df.columns) == FEATURE_COLUMNS
    assert len(df) == 2
    assert df.notna().all().all()


# ---------- normalisation ----------

def test_scheme_less_equals_https():
    a = extract_features("example.com")
    b = extract_features("https://example.com")
    assert a == b


def test_normalise_url():
    assert normalise_url("  example.com  ") == "https://example.com"
    assert normalise_url("http://x.com") == "http://x.com"
    assert normalise_url("") == ""


# ---------- specific feature behaviour ----------

def test_simple_https_url():
    f = extract_features("https://www.example.com")
    assert f["is_https"] == 1
    assert f["has_www"] == 1
    assert f["hostname_length"] == len("www.example.com")
    assert f["num_hostname_labels"] == 3
    assert f["num_subdomains"] == 1
    assert f["tld_length"] == 3
    assert f["is_ip_host"] == 0
    assert f["path_length"] == 0
    assert f["num_params"] == 0


def test_ip_host():
    f = extract_features("http://192.168.1.1:8080/admin")
    assert f["is_ip_host"] == 1
    assert f["has_port"] == 1
    assert f["is_https"] == 0
    assert f["hostname_length"] == len("192.168.1.1")


def test_query_params_and_fragments():
    f = extract_features("https://a.com/p?x=1&y=2&z=3#sec")
    assert f["num_params"] == 3
    assert f["num_ampersands"] == 2
    assert f["num_question_marks"] == 1
    assert f["num_equals"] == 3
    assert f["query_length"] == len("x=1&y=2&z=3")
    assert f["fragment_length"] == 3


def test_userinfo_and_at_sign():
    f = extract_features("https://user:pass@evil.com/")
    assert f["has_userinfo"] == 1
    assert f["num_at_signs"] == 1


def test_long_components():
    f = extract_features("https://averylongsubdomainname.example.com/" + "a" * 50)
    assert f["longest_hostname_label"] == len("averylongsubdomainname")
    assert f["longest_path_segment"] == 50


def test_digit_ratio():
    f = extract_features("https://a1b2.example.com")
    assert f["num_digits"] == 2
    assert f["hostname_digit_ratio"] == pytest.approx(2 / len("a1b2.example.com"))


def test_is_ip_host_unit():
    assert is_ip_host("192.168.0.1")
    assert is_ip_host("::1")
    assert not is_ip_host("example.com")
    assert not is_ip_host("999.1.1.1")
    assert not is_ip_host("")


# ---------- robustness ----------

def test_empty_url_safe():
    f = extract_features("")
    assert list(f.keys()) == FEATURE_COLUMNS
    assert all(v == 0 for v in f.values())


def test_none_url_safe():
    f = extract_features(None)
    assert all(v == 0 for v in f.values())


def test_garbage_url_safe():
    f = extract_features("ht tp://%%%")
    assert list(f.keys()) == FEATURE_COLUMNS  # schema preserved, no exception


def test_unicode_url_safe():
    f = extract_features("https://./")
    assert f["url_length"] > 0
    assert list(f.keys()) == FEATURE_COLUMNS


def test_very_long_url():
    f = extract_features("https://example.com/" + "a" * 5000)
    assert f["longest_path_segment"] == 5000


# ---------- input validation ----------

def test_validate_url_input():
    assert validate_url_input("")[0] is False
    assert validate_url_input("   ")[0] is False
    assert validate_url_input("has space.com")[0] is False
    assert validate_url_input("a" * 3000)[0] is False
    ok, _ = validate_url_input("https://example.com")
    assert ok is True
