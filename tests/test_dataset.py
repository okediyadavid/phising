"""Basic tests for the downloaded PhiUSIIL dataset.

These tests verify that the raw CSV exists, is readable, contains the
expected URL and target columns, uses the documented class labels, and is
not empty. Run with:

    pytest tests/ -v
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.download_dataset import OUTPUT_PATH  # noqa: E402
from src.data.inspect_dataset import TARGET_COLUMN, URL_COLUMN, load_dataset  # noqa: E402

# Documented UCI labels: 1 = legitimate, 0 = phishing.
EXPECTED_LABELS = {0, 1}


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    """Load the raw dataset once per test module."""
    if not OUTPUT_PATH.exists():
        pytest.skip(f"Dataset not found at {OUTPUT_PATH}; run download_dataset.py first.")
    return load_dataset(OUTPUT_PATH)


def test_dataset_file_exists() -> None:
    assert OUTPUT_PATH.exists(), f"Missing dataset file: {OUTPUT_PATH}"


def test_dataset_not_empty(dataset: pd.DataFrame) -> None:
    assert len(dataset) > 0, "Dataset has zero rows"
    assert len(dataset.columns) > 0, "Dataset has zero columns"


def test_url_column_exists(dataset: pd.DataFrame) -> None:
    assert URL_COLUMN in dataset.columns, (
        f"Expected URL column '{URL_COLUMN}' not found. "
        f"Columns: {list(dataset.columns)}"
    )


def test_target_column_exists(dataset: pd.DataFrame) -> None:
    assert TARGET_COLUMN in dataset.columns, (
        f"Expected target column '{TARGET_COLUMN}' not found. "
        f"Columns: {list(dataset.columns)}"
    )


def test_target_labels_documented(dataset: pd.DataFrame) -> None:
    unique_labels = set(dataset[TARGET_COLUMN].dropna().unique())
    assert unique_labels == EXPECTED_LABELS, (
        f"Unexpected labels {unique_labels}; expected {EXPECTED_LABELS} "
        "(0 = phishing, 1 = legitimate per UCI documentation)"
    )
