"""Build the recent evaluation dataset (Phase 3C).

Combines the collected recent sources:

* phishing  — parsed OpenPhish feed records (``data/raw/openphish_parsed_*.csv``)
* legitimate candidates — Tranco-derived records (``data/raw/tranco_candidates_*.csv``)

Processing rules:

1. Concatenate all available source files.
2. Drop rows without a usable http(s) URL.
3. Remove duplicate URLs (keep first, record source priority order:
   phishing sources first so a URL listed as phishing is never relabelled
   legitimate by a later candidate source — conflicts are reported).
4. **Exclude any URL whose domain already appears in the benchmark
   (PhiUSIIL cleaned) data** — both exact URL matches and same-domain matches,
   to prevent train/test leakage of domain identity.
5. Save ``data/processed/recent_dataset.csv`` with columns:
   ``url``, ``label``, ``source``, ``collection_date``.
6. Write ``reports/recent_data_report.txt`` documenting counts, sources,
   date coverage, duplicates and overlap exclusions.

The recent dataset is used ONLY for evaluation of the already-trained model
(Phase 7) — never for training or tuning.

Usage:
    python src/data/recent_dataset.py
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BENCHMARK_CSV = PROCESSED_DIR / "phiusiil_cleaned.csv"
OUT_CSV = PROCESSED_DIR / "recent_dataset.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "recent_data_report.txt"

# Source priority for conflict resolution: lower index wins.
SOURCE_PRIORITY = {"openphish": 0, "tranco": 1}


def extract_domain(url: str) -> str:
    """Return lowercase hostname for a URL string; '' if unparseable."""
    try:
        host = urlparse(url if "://" in url else "https://" + url).hostname
    except Exception:
        return ""
    if not host:
        return ""
    host = host.strip().lower()
    # Reject hosts containing whitespace or other obviously invalid chars —
    # urlparse is lenient and would otherwise accept e.g. "not a url".
    if any(c.isspace() for c in host) or len(host) > 253:
        return ""
    return host


def load_sources(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Load all parsed recent-source CSVs from data/raw/."""
    frames = []
    # OpenPhish parsed files
    for path in sorted(raw_dir.glob("openphish_parsed_*.csv")):
        df = pd.read_csv(path)
        df["_file"] = path.name
        frames.append(df)
    # Tranco candidate files
    for path in sorted(raw_dir.glob("tranco_candidates_*.csv")):
        df = pd.read_csv(path)
        df["_file"] = path.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(
            f"No recent-source files found in {raw_dir}. "
            "Run src/data/openphish.py and/or src/data/tranco.py first."
        )
    return pd.concat(frames, ignore_index=True)


def build_recent_dataset(raw_dir: Path = RAW_DIR,
                         benchmark_csv: Path = BENCHMARK_CSV) -> tuple[pd.DataFrame, dict]:
    """Merge sources, deduplicate, remove benchmark overlap; return (df, stats)."""
    stats: dict = {}
    df = load_sources(raw_dir)
    stats["source_rows_total"] = len(df)
    stats["source_files"] = sorted(df["_file"].unique().tolist())

    # Usable URLs only
    df["url"] = df["url"].astype(str).str.strip()
    usable = df["url"].str.lower().str.startswith(("http://", "https://"))
    stats["removed_unusable_url"] = int((~usable).sum())
    df = df[usable].copy()

    # Normalise URL for dedup (lowercase scheme+host, strip trailing '/'),
    # but keep the original string for output.
    df["_norm"] = df["url"].str.lower().str.rstrip("/")
    df["_domain"] = df["url"].map(extract_domain)

    # Label-conflict check: same normalised URL with different labels.
    conflicts = df.groupby("_norm")["label"].nunique()
    conflicted = set(conflicts[conflicts > 1].index)
    stats["conflicted_urls"] = len(conflicted)
    if conflicted:
        # Keep the higher-priority source's label; report the rest.
        df["_prio"] = df["source"].map(SOURCE_PRIORITY).fillna(99)
        keep_idx = (df[~df["_norm"].isin(conflicted)]
                    .index.tolist()
                    + df[df["_norm"].isin(conflicted)]
                    .sort_values(["_norm", "_prio"])
                    .groupby("_norm").head(1).index.tolist())
        stats["conflict_rows_removed"] = int(len(df) - len(keep_idx))
        df = df.loc[sorted(keep_idx)].copy()
    else:
        stats["conflict_rows_removed"] = 0

    # Deduplicate on normalised URL (first occurrence after conflict pass).
    stats["duplicate_urls_removed"] = int(df.duplicated(subset=["_norm"]).sum())
    df = df.drop_duplicates(subset=["_norm"], keep="first")

    stats["rows_before_overlap_check"] = len(df)
    stats["class_dist_before_overlap"] = {
        int(k): int(v) for k, v in df["label"].value_counts().items()}

    # --- Benchmark overlap removal ---------------------------------------
    bench_domains: set[str] = set()
    bench_urls: set[str] = set()
    if benchmark_csv.exists():
        bench = pd.read_csv(benchmark_csv, usecols=["URL", "Domain"])
        bench_urls = set(bench["URL"].astype(str).str.lower().str.rstrip("/"))
        bench_domains = set(bench["Domain"].astype(str).str.lower())
    else:
        stats["benchmark_missing"] = True

    exact_overlap = df["_norm"].isin(bench_urls)
    domain_overlap = df["_domain"].isin(bench_domains)
    stats["removed_exact_url_overlap"] = int(exact_overlap.sum())
    stats["removed_domain_overlap"] = int((domain_overlap & ~exact_overlap).sum())
    df = df[~exact_overlap & ~domain_overlap].copy()

    stats["clean_rows"] = len(df)
    stats["class_dist_final"] = {
        int(k): int(v) for k, v in df["label"].value_counts().items()}
    stats["unique_domains"] = int(df["_domain"].nunique())
    stats["collection_dates"] = sorted(df["collection_date"].dropna().unique().tolist())

    out = df[["url", "label", "source", "collection_date"]].reset_index(drop=True)
    out = out.rename(columns={"url": "url"})
    return out, stats


def build_report(stats: dict) -> str:
    lines = []
    add = lines.append
    add("=" * 70)
    add("Recent Dataset Collection Report")
    add("=" * 70)
    add("")
    add("SOURCES")
    for f in stats.get("source_files", []):
        add(f"  - {f}")
    add("")
    add("RECORD COUNTS")
    add(f"  Source rows total          : {stats['source_rows_total']}")
    add(f"  Unusable URLs removed      : {stats['removed_unusable_url']}")
    add(f"  Conflicting URLs           : {stats['conflicted_urls']} "
        f"({stats['conflict_rows_removed']} rows removed)")
    add(f"  Duplicate URLs removed     : {stats['duplicate_urls_removed']}")
    add(f"  Rows before overlap check  : {stats['rows_before_overlap_check']}")
    add(f"  Exact URL overlap w/ bench : {stats['removed_exact_url_overlap']}")
    add(f"  Domain overlap w/ bench    : {stats['removed_domain_overlap']}")
    add(f"  FINAL recent dataset rows  : {stats['clean_rows']}")
    add("")
    add("CLASS DISTRIBUTION")
    add("  Before overlap removal:")
    for k in sorted(stats["class_dist_before_overlap"]):
        add(f"    label={k}: {stats['class_dist_before_overlap'][k]}")
    add("  Final:")
    for k in sorted(stats["class_dist_final"]):
        add(f"    label={k}: {stats['class_dist_final'][k]}")
    add("")
    add(f"  Unique domains in recent set: {stats['unique_domains']}")
    add(f"  Collection dates            : {stats['collection_dates']}")
    add("")
    add("=" * 70)
    return "\n".join(lines)


def main() -> int:
    try:
        df, stats = build_recent_dataset()
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    REPORT_PATH.write_text(build_report(stats), encoding="utf-8")

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(build_report(stats))
    print(f"\nRecent dataset saved to: {OUT_CSV}")
    print(f"Report saved to        : {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
