"""Inspect the raw PhiUSIIL dataset and write a report.

Reads ``data/raw/phiusiil_original.csv`` and reports:
  * dataset dimensions
  * all column names
  * data types
  * missing values per column
  * duplicate rows and duplicate URL values
  * class distribution (with percentages)
  * unique values in the target column
  * a small sample of records

The report is saved to ``reports/dataset_inspection.txt``.
No records are modified or removed.

Usage:
    python src/data/inspect_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil_original.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_inspection.txt"

# UCI documents label 1 = legitimate, 0 = phishing for this dataset.
TARGET_COLUMN = "label"
URL_COLUMN = "URL"
CLASS_LABELS = {0: "phishing", 1: "legitimate"}


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV, raising a clear error if it is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Run `python src/data/download_dataset.py` first."
        )
    return pd.read_csv(path)


def build_report(df: pd.DataFrame, data_path: Path = DATA_PATH) -> str:
    """Build the full inspection report as a string."""
    lines: list[str] = []
    add = lines.append

    add("=" * 70)
    add("PhiUSIIL Dataset Inspection Report")
    add("=" * 70)
    add(f"Source file : {data_path}")
    add(f"Generated   : {pd.Timestamp.now()}")
    add("")

    # --- Dimensions -----------------------------------------------------
    add("-" * 70)
    add("DIMENSIONS")
    add("-" * 70)
    add(f"Rows    : {len(df)}")
    add(f"Columns : {len(df.columns)}")
    add("")

    # --- Column names ---------------------------------------------------
    add("-" * 70)
    add("COLUMN NAMES")
    add("-" * 70)
    for i, col in enumerate(df.columns, start=1):
        add(f"  {i:>3}. {col}")
    add("")

    # --- Data types -----------------------------------------------------
    add("-" * 70)
    add("DATA TYPES")
    add("-" * 70)
    add(df.dtypes.to_string())
    add("")

    # --- Missing values -------------------------------------------------
    add("-" * 70)
    add("MISSING VALUES (per column)")
    add("-" * 70)
    missing = df.isna().sum()
    missing_nonzero = missing[missing > 0]
    if missing_nonzero.empty:
        add("No missing values found in any column.")
    else:
        for col, count in missing_nonzero.items():
            pct = 100.0 * count / len(df)
            add(f"  {col}: {count} ({pct:.2f}%)")
    add("")

    # --- Duplicates -----------------------------------------------------
    add("-" * 70)
    add("DUPLICATES")
    add("-" * 70)
    dup_rows = df.duplicated().sum()
    add(f"Fully duplicated rows : {dup_rows} ({100.0 * dup_rows / len(df):.2f}%)")

    if URL_COLUMN in df.columns:
        dup_urls = df[URL_COLUMN].duplicated().sum()
        unique_urls = df[URL_COLUMN].nunique()
        add(f"Duplicate URL values  : {dup_urls} (unique URLs: {unique_urls})")
    else:
        add(f"Duplicate URL values  : N/A (column '{URL_COLUMN}' not found)")
    add("")

    # --- Class distribution ---------------------------------------------
    add("-" * 70)
    add("CLASS DISTRIBUTION")
    add("-" * 70)
    add("Target column : 'label'")
    add("Label mapping : 1 = legitimate, 0 = phishing (per UCI documentation)")
    add("")
    if TARGET_COLUMN in df.columns:
        counts = df[TARGET_COLUMN].value_counts().sort_index()
        for value, count in counts.items():
            pct = 100.0 * count / len(df)
            meaning = CLASS_LABELS.get(value, "(unknown label)")
            add(f"  label={value} ({meaning}): {count} ({pct:.2f}%)")
        add(f"  Total: {len(df)}")
    else:
        add(f"Target column '{TARGET_COLUMN}' not found — distribution unavailable.")
    add("")

    # --- Unique target values -------------------------------------------
    add("-" * 70)
    add("UNIQUE VALUES IN TARGET COLUMN")
    add("-" * 70)
    if TARGET_COLUMN in df.columns:
        uniques = sorted(df[TARGET_COLUMN].dropna().unique().tolist())
        add(f"  {uniques}")
    else:
        add(f"  Target column '{TARGET_COLUMN}' not found.")
    add("")

    # --- Sample records --------------------------------------------------
    add("-" * 70)
    add("SAMPLE RECORDS (first 5 rows)")
    add("-" * 70)
    add(df.head(5).to_string())
    add("")

    add("=" * 70)
    add("End of report")
    return "\n".join(lines)


def main() -> int:
    try:
        df = load_dataset()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    report = build_report(df)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    # The dataset can contain characters outside the Windows console
    # encoding (cp1252); print with replacement characters instead of
    # crashing. The saved report always contains the full text.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass  # non-standard stdout (e.g. captured by pytest)
    print(report)
    print(f"\nReport saved to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
