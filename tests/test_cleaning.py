"""Tests for the Phase-2 dataset cleaning pipeline."""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.clean_dataset import (  # noqa: E402
    CLEAN_PATH,
    OUTPUT_COLUMNS,
    RETAINED_FEATURES,
    clean_dataset,
)
from src.data.download_dataset import OUTPUT_PATH as RAW_PATH  # noqa: E402


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    if not RAW_PATH.exists():
        pytest.skip("Raw dataset missing; run download_dataset.py first.")
    return pd.read_csv(RAW_PATH)


@pytest.fixture(scope="module")
def cleaned(raw_df) -> tuple[pd.DataFrame, dict]:
    return clean_dataset(raw_df)


def test_cleaned_file_exists() -> None:
    assert CLEAN_PATH.exists(), "Run src/data/clean_dataset.py first."


def test_output_columns_exact(cleaned) -> None:
    df, _ = cleaned
    assert list(df.columns) == OUTPUT_COLUMNS


def test_no_excluded_columns_present(cleaned) -> None:
    df, _ = cleaned
    for banned in ["Title", "LineOfCode", "NoOfImage", "Bank", "URLCharProb",
                   "TLDLegitimateProb", "URLSimilarityIndex"]:
        assert banned not in df.columns


def test_urls_unique(cleaned) -> None:
    df, _ = cleaned
    assert df["URL"].is_unique


def test_labels_valid(cleaned) -> None:
    df, _ = cleaned
    assert set(df["label"].unique()) <= {0, 1}


def test_no_missing_urls(cleaned) -> None:
    df, _ = cleaned
    assert df["URL"].notna().all()
    assert (df["URL"].astype(str).str.strip() != "").all()


def test_row_count_reconciles(cleaned) -> None:
    df, stats = cleaned
    removed = (stats["removed_missing_url"] + stats["removed_invalid_label"]
               + stats["removed_conflict_rows"]
               + stats["duplicate_url_rows_removed"])
    assert stats["original_rows"] - removed == stats["cleaned_rows"] == len(df)


def test_class_distribution_preserved(cleaned) -> None:
    df, stats = cleaned
    assert stats["class_dist_after"] == {
        int(k): int(v) for k, v in df["label"].value_counts().items()
    }


def test_cleaned_file_matches_function(raw_df) -> None:
    """The saved CSV must equal what clean_dataset() produces."""
    df, _ = clean_dataset(raw_df)
    saved = pd.read_csv(CLEAN_PATH)
    pd.testing.assert_frame_equal(
        df.reset_index(drop=True), saved.reset_index(drop=True)
    )
