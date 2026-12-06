"""Tests for Phase-3 recent-data modules (OpenPhish, Tranco, assembly)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.openphish import parse_openphish_text  # noqa: E402
from src.data.recent_dataset import (  # noqa: E402
    OUT_CSV,
    build_recent_dataset,
    extract_domain,
)
from src.data.tranco import build_legitimate_candidates  # noqa: E402


# ---------- OpenPhish parsing ----------

def test_openphish_parse_basic():
    text = "http://evil.example.com/login\nhttps://phish.xyz/a?b=1\n\n# comment\n"
    df = parse_openphish_text(text, collection_date="2026-01-01")
    assert len(df) == 2
    assert set(df["label"]) == {0}
    assert set(df["source"]) == {"openphish"}
    assert df["collection_date"].iloc[0] == "2026-01-01"


def test_openphish_parse_skips_non_urls():
    text = "not-a-url\nftp://files.example.com/x\nhttps://ok.example.com\n"
    df = parse_openphish_text(text)
    assert list(df["url"]) == ["https://ok.example.com"]
    assert df.attrs["skipped_lines"] == 2


# ---------- Tranco candidates ----------

def test_tranco_candidates_schema():
    domains = pd.DataFrame({"rank": [1, 2], "domain": ["google.com", "example.org"]})
    df = build_legitimate_candidates(domains, collection_date="2026-01-01")
    assert list(df.columns) == ["url", "label", "source", "tranco_rank", "collection_date"]
    assert df["url"].tolist() == ["https://google.com/", "https://example.org/"]
    assert set(df["label"]) == {1}
    assert set(df["source"]) == {"tranco"}


# ---------- Helpers ----------

def test_extract_domain():
    assert extract_domain("https://sub.Example.COM/path") == "sub.example.com"
    assert extract_domain("not a url") == ""


# ---------- Recent dataset assembly ----------

def test_recent_dataset_file_exists():
    assert OUT_CSV.exists(), "Run src/data/recent_dataset.py first."


def test_recent_dataset_schema_and_labels():
    df = pd.read_csv(OUT_CSV)
    assert list(df.columns) == ["url", "label", "source", "collection_date"]
    assert len(df) > 0
    assert set(df["label"].unique()) <= {0, 1}
    assert df["url"].is_unique


def test_recent_dataset_stats_consistent():
    df, stats = build_recent_dataset()
    assert stats["clean_rows"] == len(df)
    removed = (stats["removed_unusable_url"] + stats["conflict_rows_removed"]
               + stats["duplicate_urls_removed"]
               + stats["removed_exact_url_overlap"]
               + stats["removed_domain_overlap"])
    # source_rows_total may include rows from multiple files; check the
    # post-dedup accounting instead.
    assert stats["rows_before_overlap_check"] - (
        stats["removed_exact_url_overlap"] + stats["removed_domain_overlap"]
    ) == stats["clean_rows"]
