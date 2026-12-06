"""Tranco legitimate-URL candidate collection (Phase 3B).

Tranco (https://tranco-list.eu) publishes a daily-ranked list of the most
visited domains, aggregated from several TLS/HTTP ranking sources. We use it
as a source of *candidate* legitimate URLs.

IMPORTANT — labelling caveat (see docs/labelling_methodology.md):
A high Tranco rank means a domain is *popular*, not that every URL on it is
verified legitimate, and a domain can host phishing pages under some paths.
We therefore:

* construct only the bare origin URL ``https://{domain}/`` (no deep paths),
* label records ``label = 1`` as *legitimate candidates*,
* record ``source`` and ``collection_date`` for every row,
* exclude any candidate whose domain already appears in the benchmark
  training data (see recent_dataset.py).

No candidate URL is ever visited — features are computed from URL text only.

Usage:
    python src/data/tranco.py                 # top 100,000 domains
    python src/data/tranco.py --top-n 50000
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

TRANCO_ZIP_URL = "https://tranco-list.eu/top-1m.csv.zip"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_TOP_N = 100_000


def download_tranco(top_n: int = DEFAULT_TOP_N,
                    raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Download the Tranco top-1M list and return the top ``top_n`` domains.

    The published file is a zip containing a CSV with columns
    ``rank,domain`` (one domain per line, ranked 1..1,000,000).

    Returns a DataFrame with columns ``rank`` and ``domain``.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    out_csv = raw_dir / f"tranco_top{top_n}_{stamp}.csv"

    if out_csv.exists():
        print(f"Tranco list already downloaded: {out_csv}")
        return pd.read_csv(out_csv)

    print(f"Downloading Tranco list from {TRANCO_ZIP_URL} ...")
    try:
        with urllib.request.urlopen(TRANCO_ZIP_URL, timeout=120) as resp:
            blob = resp.read()
    except Exception as exc:
        raise RuntimeError(f"Failed to download Tranco list: {exc}") from exc

    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not names:
                raise RuntimeError(f"No CSV found inside Tranco zip: {zf.namelist()}")
            with zf.open(names[0]) as fh:
                # The Tranco CSV has NO header row: "rank,domain" per line.
                df = pd.read_csv(fh, header=None, names=["rank", "domain"])
    except zipfile.BadZipFile as exc:
        raise RuntimeError("Tranco download was not a valid zip archive.") from exc

    df = df[["rank", "domain"]].dropna().head(top_n).reset_index(drop=True)

    df.to_csv(out_csv, index=False)
    print(f"Saved {len(df)} domains to {out_csv}")
    return df


def build_legitimate_candidates(domains: pd.DataFrame,
                               collection_date: str | None = None) -> pd.DataFrame:
    """Turn Tranco domains into labelled legitimate-candidate URL records.

    Parameters
    ----------
    domains : pd.DataFrame
        Output of :func:`download_tranco` (columns ``rank``, ``domain``).
    collection_date : str, optional
        ISO date of collection; defaults to today.

    Returns
    -------
    pd.DataFrame
        Columns: ``url``, ``label``, ``source``, ``tranco_rank``,
        ``collection_date``.
    """
    collection_date = collection_date or date.today().isoformat()

    # Construct the bare origin URL. Tranco entries are registrable domains
    # (eTLD+1 style), so https://{domain}/ is a well-formed URL.
    df = pd.DataFrame({
        "url": "https://" + domains["domain"].astype(str).str.strip() + "/",
        "label": 1,  # legitimate *candidate* — see labelling methodology doc
        "source": "tranco",
        "tranco_rank": domains["rank"],
        "collection_date": collection_date,
    })
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N,
                        help=f"Number of top domains to keep (default {DEFAULT_TOP_N}).")
    args = parser.parse_args()

    try:
        domains = download_tranco(top_n=args.top_n)
        candidates = build_legitimate_candidates(domains)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out = RAW_DIR / f"tranco_candidates_top{args.top_n}.csv"
    candidates.to_csv(out, index=False)
    print(f"Candidate records : {len(candidates)}")
    print(f"Saved to          : {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
