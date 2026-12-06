"""Build cached feature matrices for benchmark and recent datasets (Phase 5).

Runs the Phase-4 extractor over every URL in:

* ``data/processed/phiusiil_cleaned.csv``  -> ``data/processed/features_benchmark.csv.gz``
* ``data/processed/recent_dataset.csv``    -> ``data/processed/features_recent.csv.gz``

Each output has columns ``url`` + the 32 ``FEATURE_COLUMNS``. The ``url``
column is kept for traceability only — the model consumes feature columns.

Extraction is the slow step (~1-2 min per 100k URLs), so results are cached:
re-running skips files that already exist unless ``--force`` is given.

Usage:
    python src/models/prepare_features.py [--force]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.url_features import FEATURE_COLUMNS, extract_features_batch  # noqa: E402

PROCESSED = PROJECT_ROOT / "data" / "processed"
BENCH_CSV = PROCESSED / "phiusiil_cleaned.csv"
RECENT_CSV = PROCESSED / "recent_dataset.csv"
BENCH_OUT = PROCESSED / "features_benchmark.csv.gz"
RECENT_OUT = PROCESSED / "features_recent.csv.gz"


def build_matrix(urls: pd.Series, out_path: Path, force: bool) -> pd.DataFrame:
    """Extract features for a URL series and cache to CSV.gz."""
    if out_path.exists() and not force:
        print(f"Cache exists, skipping: {out_path}")
        return pd.read_csv(out_path)

    t0 = time.time()
    print(f"Extracting {len(urls)} URLs -> {out_path.name} ...")
    feats = extract_features_batch(urls.tolist())
    out = pd.concat([urls.reset_index(drop=True).rename("url"), feats], axis=1)
    out.to_csv(out_path, index=False, compression="gzip")
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.1f}s ({len(urls)/elapsed:.0f} URLs/s), "
          f"{out_path.stat().st_size/1e6:.1f} MB")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true",
                        help="Re-extract even if cache files exist.")
    args = parser.parse_args()

    for src, dst, label in [
        (BENCH_CSV, BENCH_OUT, "benchmark"),
        (RECENT_CSV, RECENT_OUT, "recent"),
    ]:
        if not src.exists():
            print(f"WARNING: {label} source missing ({src}), skipping.")
            continue
        df = pd.read_csv(src)
        url_col = "URL" if "URL" in df.columns else "url"
        build_matrix(df[url_col], dst, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
