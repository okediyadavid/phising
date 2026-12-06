"""Clean the raw PhiUSIIL dataset for model training (Phase 2).

Reads ``data/raw/phiusiil_original.csv`` and writes
``data/processed/phiusiil_cleaned.csv`` containing only:

* ``URL``            — model input (raw text)
* ``Domain``         — hostname component (extractor intermediate)
* ``TLD``            — top-level domain (extractor intermediate / future encoding)
* ``label``          — target (0 = phishing, 1 = legitimate)
* 15 URL-STRING features retained for reference/validation (see
  ``docs/feature_eligibility.md``)

Cleaning rules (all removals are counted and reported):

1. Rows with missing/empty/non-string ``URL`` are removed.
2. Rows with labels outside {0, 1} are removed.
3. URLs that appear with *conflicting* labels are removed entirely — we cannot
   know which label is correct, so neither row is trusted.
4. Remaining duplicate URLs (same URL, same label) keep the first occurrence.

A cleaning report is written to ``reports/cleaning_report.txt``.
The original raw CSV is never modified.

Usage:
    python src/data/clean_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil_original.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "phiusiil_cleaned.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "cleaning_report.txt"

TARGET = "label"
URL_COL = "URL"
VALID_LABELS = {0, 1}

# Columns retained in the cleaned dataset (see docs/feature_eligibility.md).
# URL/Domain/TLD are raw extractor inputs; the rest are URL-STRING features
# kept for reference and Phase-4 extractor validation.
RETAINED_FEATURES = [
    "URLLength", "DomainLength", "IsDomainIP", "TLDLength", "NoOfSubDomain",
    "NoOfLettersInURL", "LetterRatioInURL", "NoOfDegitsInURL",
    "DegitRatioInURL", "NoOfEqualsInURL", "NoOfQMarkInURL",
    "NoOfAmpersandInURL", "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL", "IsHTTPS",
]
OUTPUT_COLUMNS = [URL_COL, "Domain", "TLD", TARGET] + RETAINED_FEATURES


def class_distribution(df: pd.DataFrame) -> dict[int, int]:
    """Return {label: count} for the target column."""
    return {int(k): int(v) for k, v in df[TARGET].value_counts().items()}


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply cleaning rules and return (cleaned_df, stats_dict)."""
    stats: dict = {"original_rows": len(df)}
    work = df.copy()

    # --- Rule 1: usable URL strings -------------------------------------
    url_ok = work[URL_COL].notna() & (work[URL_COL].astype(str).str.strip() != "")
    stats["removed_missing_url"] = int((~url_ok).sum())
    work = work[url_ok]

    # --- Rule 2: valid labels ---------------------------------------------
    label_ok = work[TARGET].isin(VALID_LABELS)
    stats["removed_invalid_label"] = int((~label_ok).sum())
    work = work[label_ok].copy()
    work[TARGET] = work[TARGET].astype(int)

    # --- Rule 3: conflicting labels for identical URLs -------------------
    # A URL is "conflicted" if it maps to more than one distinct label.
    nunique_labels = work.groupby(URL_COL)[TARGET].nunique()
    conflicted_urls = set(nunique_labels[nunique_labels > 1].index)
    stats["conflicted_urls"] = len(conflicted_urls)
    stats["removed_conflict_rows"] = int(work[URL_COL].isin(conflicted_urls).sum())
    work = work[~work[URL_COL].isin(conflicted_urls)]

    # --- Rule 4: duplicate URLs with consistent labels --------------------
    stats["duplicate_url_rows_removed"] = int(work.duplicated(subset=[URL_COL]).sum())
    work = work.drop_duplicates(subset=[URL_COL], keep="first")

    # Fully duplicated rows are a subset of the above; count separately for
    # reporting transparency.
    stats["fully_duplicated_rows"] = int(df.duplicated().sum())

    stats["cleaned_rows"] = len(work)
    stats["class_dist_before"] = class_distribution(df.dropna(subset=[TARGET]))
    stats["class_dist_after"] = class_distribution(work)

    # --- Domain statistics (data-leakage assessment for Phase 5) ----------
    domains = work["Domain"].fillna("").str.lower()
    stats["unique_domains"] = int(domains.nunique())
    urls_per_domain = domains.value_counts()
    stats["max_urls_per_domain"] = int(urls_per_domain.max()) if len(urls_per_domain) else 0
    stats["domains_with_multiple_urls"] = int((urls_per_domain > 1).sum())
    stats["top_domains"] = urls_per_domain.head(10).to_dict()

    return work[OUTPUT_COLUMNS].reset_index(drop=True), stats


def build_report(stats: dict) -> str:
    lines = []
    add = lines.append
    add("=" * 70)
    add("PhiUSIIL Cleaning Report")
    add("=" * 70)
    add("")
    add("ORIGINAL DATASET")
    add(f"  Rows    : {stats['original_rows']}")
    add("")
    add("RECORDS REMOVED (by reason)")
    add(f"  Missing/empty URL        : {stats['removed_missing_url']}")
    add(f"  Invalid label (not 0/1)  : {stats['removed_invalid_label']}")
    add(f"  Conflicting-label URLs   : {stats['removed_conflict_rows']} "
        f"({stats['conflicted_urls']} distinct URLs)")
    add(f"  Duplicate URL rows       : {stats['duplicate_url_rows_removed']}")
    add(f"  Total removed            : "
        f"{stats['original_rows'] - stats['cleaned_rows']}")
    add(f"  (Of the original rows, {stats['fully_duplicated_rows']} were "
        f"fully identical across ALL columns.)")
    add("")
    add("CLEANED DATASET")
    add(f"  Rows    : {stats['cleaned_rows']}")
    add("")
    add("CLASS DISTRIBUTION")
    add("  Before cleaning:")
    for k in sorted(stats["class_dist_before"]):
        add(f"    label={k}: {stats['class_dist_before'][k]}")
    add("  After cleaning:")
    for k in sorted(stats["class_dist_after"]):
        add(f"    label={k}: {stats['class_dist_after'][k]}")
    add("")
    add("DOMAIN STATISTICS (leakage assessment)")
    add(f"  Unique domains               : {stats['unique_domains']}")
    add(f"  Domains with >1 URL          : {stats['domains_with_multiple_urls']}")
    add(f"  Max URLs sharing one domain  : {stats['max_urls_per_domain']}")
    add("  Top 10 domains by URL count:")
    for domain, count in stats["top_domains"].items():
        add(f"    {domain}: {count}")
    add("")
    add("=" * 70)
    return "\n".join(lines)


def main() -> int:
    if not RAW_PATH.exists():
        print(f"ERROR: raw dataset not found at {RAW_PATH}", file=sys.stderr)
        return 1

    df = pd.read_csv(RAW_PATH)
    cleaned, stats = clean_dataset(df)

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(CLEAN_PATH, index=False)

    report = build_report(stats)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(report)
    print(f"\nCleaned dataset saved to: {CLEAN_PATH}")
    print(f"Cleaning report saved to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
