"""Validate our URL extractor against PhiUSIIL's retained columns (Phase 4).

Runs ``extract_features`` on a sample of cleaned benchmark URLs and compares
each overlapping feature with the dataset's own precomputed value. This is a
sanity check only — the final model uses OUR extractor's output, not the
dataset columns (definitions differ in places; see docs/feature_dictionary.md).

Output: ``reports/feature_validation.txt``

Usage:
    python src/features/validate_against_phiusiil.py [--sample 20000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_features import extract_features_batch  # noqa: E402

CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "phiusiil_cleaned.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "feature_validation.txt"

# our_feature -> (dataset_column, kind)  kind: 'exact' or 'tol' (float tol)
COMPARISONS = [
    ("url_length",             "URLLength",                  "exact"),
    ("hostname_length",        "DomainLength",               "exact"),
    ("is_ip_host",             "IsDomainIP",                 "exact"),
    ("tld_length",             "TLDLength",                  "exact"),
    ("num_subdomains",         "NoOfSubDomain",              "exact"),
    ("letter_count",           "NoOfLettersInURL",           "exact"),
    ("letter_ratio",           "LetterRatioInURL",           "tol"),
    ("num_digits",             "NoOfDegitsInURL",            "exact"),
    ("digit_ratio",            "DegitRatioInURL",            "tol"),
    ("num_equals",             "NoOfEqualsInURL",            "exact"),
    ("num_question_marks",     "NoOfQMarkInURL",             "exact"),
    ("num_ampersands",         "NoOfAmpersandInURL",         "exact"),
    ("num_special_chars",      "NoOfOtherSpecialCharsInURL", "exact"),
    ("is_https",               "IsHTTPS",                    "exact"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=20000,
                        help="Rows to sample (default 20000).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not CLEAN_CSV.exists():
        print(f"ERROR: cleaned dataset missing at {CLEAN_CSV}", file=sys.stderr)
        return 1

    cols = ["URL"] + [c for _, c, _ in COMPARISONS]
    df = pd.read_csv(CLEAN_CSV, usecols=cols)
    if len(df) > args.sample:
        df = df.sample(n=args.sample, random_state=args.seed)
    df = df.reset_index(drop=True)

    print(f"Extracting features for {len(df)} sampled URLs...")
    feats = extract_features_batch(df["URL"].tolist())

    lines = []
    add = lines.append
    add("=" * 70)
    add("Feature Validation — our extractor vs PhiUSIIL precomputed values")
    add("=" * 70)
    add(f"Sample size : {len(df)} (seed={args.seed})")
    add("Note: exact-match rates below measure DEFINITION agreement, not "
        "correctness. The model uses OUR features; mismatches are expected "
        "where upstream definitions are ambiguous.")
    add("")
    add(f"{'our feature':<24}{'dataset col':<28}{'match %':>10}  note")
    add("-" * 70)

    for our_col, ds_col, kind in COMPARISONS:
        ours = feats[our_col].to_numpy(dtype=float)
        theirs = df[ds_col].to_numpy(dtype=float)
        if kind == "exact":
            match = (ours == theirs).mean() * 100
        else:
            match = (np.isclose(ours, theirs, atol=1e-6)).mean() * 100
        note = ""
        if our_col == "url_length":
            note = "upstream length convention ambiguous (~13% expected diff)"
        add(f"{our_col:<24}{ds_col:<28}{match:>9.2f}%  {note}")

    add("")
    add("=" * 70)
    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(report)
    print(f"\nReport saved to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
