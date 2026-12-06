"""OpenPhish phishing-URL feed ingestion (Phase 3A).

OpenPhish publishes phishing URL feeds. Two access tiers exist:

* **Community feed** — ``https://openphish.com/feed.txt``, publicly
  accessible, plain-text list of recently observed phishing URLs.
* **Academic / premium feed** — requires an approved API key from
  OpenPhish. The project owner has NOT yet obtained academic access.

This module therefore:

* defaults to the **public community feed** (no credentials needed),
* accepts a configurable feed URL and optional API key so the academic feed
  can be swapped in once access is granted — no code change required,
* preserves the raw downloaded feed on disk,
* parses "one URL per line" text into labelled records
  (``label = 0`` = phishing, matching the PhiUSIIL/UCI mapping),
* NEVER visits the URLs in the feed — they are data, not fetch targets.

If academic access is later granted, set ``OPENPHISH_FEED_URL`` and
``OPENPHISH_API_KEY`` (e.g. via environment variables or arguments).

Usage:
    python src/data/openphish.py
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from datetime import date, datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Public community feed — no key required.
DEFAULT_FEED_URL = "https://openphish.com/feed.txt"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def fetch_feed(feed_url: str = DEFAULT_FEED_URL,
               api_key: str | None = None,
               timeout: int = 60) -> str:
    """Download the feed text. ``api_key`` is sent as a Bearer token if given."""
    headers = {"User-Agent": "phishing-url-detection-research/0.1"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(feed_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch OpenPhish feed {feed_url}: {exc}") from exc


def parse_openphish_text(text: str,
                         collection_date: str | None = None,
                         source: str = "openphish") -> pd.DataFrame:
    """Parse feed text (one URL per line) into labelled records.

    Blank lines and comments (lines starting with '#') are ignored.
    Only http/https URLs are kept; anything else is skipped and counted.
    """
    collection_date = collection_date or date.today().isoformat()
    urls, skipped = [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        # Some feeds prefix entries with metadata separated by commas/whitespace;
        # take the first whitespace-separated token that looks like a URL.
        candidate = line.split()[0] if line.split() else ""
        if candidate.lower().startswith(("http://", "https://")):
            urls.append(candidate)
        else:
            skipped += 1

    df = pd.DataFrame({
        "url": urls,
        "label": 0,  # phishing — consistent with UCI/PhiUSIIL mapping
        "source": source,
        "collection_date": collection_date,
    })
    df.attrs["skipped_lines"] = skipped
    return df


def ingest_openphish(feed_url: str | None = None,
                     api_key: str | None = None,
                     raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Fetch the feed, save the raw text, and return parsed records."""
    feed_url = feed_url or os.environ.get("OPENPHISH_FEED_URL", DEFAULT_FEED_URL)
    api_key = api_key or os.environ.get("OPENPHISH_API_KEY")

    collected_at = datetime.now().isoformat(timespec="seconds")
    text = fetch_feed(feed_url, api_key=api_key)

    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = date.today().isoformat()
    raw_path = raw_dir / f"openphish_feed_{stamp}.txt"
    raw_path.write_text(text, encoding="utf-8")
    print(f"Raw feed saved to: {raw_path} "
          f"({len(text)} chars, collected {collected_at})")

    df = parse_openphish_text(text, collection_date=stamp)
    print(f"Parsed records : {len(df)} phishing URLs "
          f"({df.attrs['skipped_lines']} non-URL lines skipped)")
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feed-url", default=None,
                        help="Feed URL (default: public community feed, "
                             "or $OPENPHISH_FEED_URL).")
    parser.add_argument("--api-key", default=None,
                        help="API key for the academic/premium feed "
                             "(or $OPENPHISH_API_KEY).")
    args = parser.parse_args()

    try:
        df = ingest_openphish(feed_url=args.feed_url, api_key=args.api_key)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out = RAW_DIR / f"openphish_parsed_{date.today().isoformat()}.csv"
    df.to_csv(out, index=False)
    print(f"Parsed CSV saved to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
