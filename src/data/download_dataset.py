"""Download the PhiUSIIL Phishing URL Dataset from the UCI ML Repository.

Dataset: PhiUSIIL Phishing URL Dataset (UCI dataset ID 967)
Source:  https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset

The script fetches the dataset via the official ``ucimlrepo`` package,
combines the feature and target dataframes into a single table (preserving
the original column names and values), and saves it as CSV.

Usage:
    python src/data/download_dataset.py            # skip if file exists
    python src/data/download_dataset.py --force    # always re-download
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running this file directly (python src/data/download_dataset.py)
# as well as importing it as ``src.data.download_dataset``.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from ucimlrepo import fetch_ucirepo

UCI_DATASET_ID = 967
DATASET_NAME = "PhiUSIIL Phishing URL Dataset"

# data/raw/phiusiil_original.csv relative to the project root
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "phiusiil_original.csv"


def download_dataset(output_path: Path = OUTPUT_PATH, force: bool = False) -> pd.DataFrame:
    """Fetch the PhiUSIIL dataset from UCI and save it as a CSV.

    Parameters
    ----------
    output_path : Path
        Destination CSV path.
    force : bool
        If True, re-download even when the file already exists.

    Returns
    -------
    pd.DataFrame
        The combined dataset (features + target column).
    """
    if output_path.exists() and not force:
        print(f"Dataset already exists at {output_path} — skipping download.")
        print("Use --force to re-download.")
        return pd.read_csv(output_path)

    print(f"Downloading {DATASET_NAME} (UCI ID {UCI_DATASET_ID})...")
    try:
        fetched = fetch_ucirepo(id=UCI_DATASET_ID)
    except Exception as exc:  # network / API failures surface here
        raise RuntimeError(
            f"Failed to download dataset {UCI_DATASET_ID} from UCI: {exc}"
        ) from exc

    features = fetched.data.features
    targets = fetched.data.targets

    if features is None or targets is None:
        raise RuntimeError(
            "UCI returned an unexpected response: features or targets are missing."
        )

    # Combine features and targets side-by-side, preserving original names.
    df = pd.concat([features.reset_index(drop=True),
                    targets.reset_index(drop=True)], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Download complete.")
    print(f"  Rows    : {len(df)}")
    print(f"  Columns : {len(df.columns)}")
    print(f"  Saved to: {output_path}")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download the dataset even if the CSV already exists.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Output CSV path (default: data/raw/phiusiil_original.csv).",
    )
    args = parser.parse_args()

    try:
        download_dataset(output_path=args.output, force=args.force)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
