"""URL-form augmentation for the legitimate class (Phase 5 revision).

Motivation (documented in PROJECT_PROGRESS.md Phase 6/7): 100% of
PhiUSIIL legitimate URLs have the canonical form ``https://www.<domain>``
with an EMPTY path, while phishing URLs appear in diverse forms. The model
therefore learned URL *format* as a legitimacy signal and flags real-world
legit URLs (e.g. Tranco ``https://domain/`` candidates) as phishing ~100%
of the time.

Fix: augment ONLY the legitimate rows with URL-form variants, so the
legitimate class covers the same form diversity the phishing class already
has. Phishing rows pass through unchanged — they are already form-diverse
(phishing ``has_www`` mean = 0.415), and augmenting them could blur genuine
phishing patterns.

Variants generated per legitimate URL (deduplicated):

* ``v0`` original
* ``v1`` www-prefix toggled (strip ``www.`` if present, else add it)
* ``v2`` trailing ``/`` toggled on an empty path
* ``v3`` both toggles combined

Labels are preserved: a URL-form variant of a legitimate URL is still
legitimate; we never invent content, only reformat the URL string.

Output: ``data/processed/phiusiil_augmented.csv``
columns: ``aug_id, url, label, domain, variant``

Usage:
    python src/data/augment_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path
from urllib.parse import urlparse, urlunparse

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.recent_dataset import extract_domain  # noqa: E402

CLEAN_CSV = PROJECT_ROOT / "data" / "processed" / "phiusiil_cleaned.csv"
OUT_CSV = PROJECT_ROOT / "data" / "processed" / "phiusiil_augmented.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "augmentation_report.txt"

LEGIT_LABEL = 1


def toggle_www(url: str) -> str:
    """Return the URL with the 'www.' prefix added or removed."""
    p = urlparse(url)
    host = p.netloc
    if host.lower().startswith("www."):
        host = host[4:]
    else:
        host = "www." + host
    return urlunparse((p.scheme, host, p.path, p.params, p.query, p.fragment))


def toggle_trailing_slash(url: str) -> str:
    """Toggle a lone '/' path on URLs whose path is empty or '/'."""
    p = urlparse(url)
    if p.path in ("", "/"):
        new_path = "/" if p.path == "" else ""
        return urlunparse((p.scheme, p.netloc, new_path, p.params,
                           p.query, p.fragment))
    return url  # non-empty path: no safe slash toggle


def url_variants(url: str) -> list[tuple[str, int]]:
    """Return [(variant_url, variant_id)] deduplicated, original first."""
    cands = [
        (url, 0),
        (toggle_www(url), 1),
        (toggle_trailing_slash(url), 2),
        (toggle_trailing_slash(toggle_www(url)), 3),
    ]
    seen, out = set(), []
    for u, v in cands:
        if u not in seen:
            seen.add(u)
            out.append((u, v))
    return out


def build_augmented(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Augment legit rows; pass phishing rows through unchanged."""
    stats = {"input_rows": len(df)}
    rows = []
    aug_id = 0

    legit = df[df["label"] == LEGIT_LABEL]
    phish = df[df["label"] != LEGIT_LABEL]

    n_variants = []
    for _, r in legit.iterrows():
        for u, v in url_variants(r["URL"]):
            rows.append({
                "aug_id": aug_id,
                "url": u,
                "label": int(r["label"]),
                "domain": extract_domain(u) or str(r.get("Domain", "")),
                "variant": v,
            })
            aug_id += 1
        n_variants.append(len(url_variants(r["URL"])))

    for _, r in phish.iterrows():
        rows.append({
            "aug_id": aug_id,
            "url": r["URL"],
            "label": int(r["label"]),
            "domain": str(r.get("Domain", "")),
            "variant": 0,
        })
        aug_id += 1

    out = pd.DataFrame(rows)
    stats.update({
        "legit_input": len(legit),
        "phish_input": len(phish),
        "legit_output": int((out["label"] == LEGIT_LABEL).sum()),
        "phish_output": int((out["label"] != LEGIT_LABEL).sum()),
        "output_rows": len(out),
        "mean_variants_per_legit": float(pd.Series(n_variants).mean()),
        "unique_output_urls": int(out["url"].nunique()),
    })
    # Report any cross-row URL collisions (kept — aug_id disambiguates).
    stats["duplicate_output_urls"] = int(out["url"].duplicated().sum())
    return out, stats


def main() -> int:
    if not CLEAN_CSV.exists():
        print(f"ERROR: cleaned dataset missing at {CLEAN_CSV}", file=sys.stderr)
        return 1
    df = pd.read_csv(CLEAN_CSV, usecols=["URL", "Domain", "label"])
    out, stats = build_augmented(df)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    lines = [
        "=" * 70,
        "URL-Form Augmentation Report",
        "=" * 70,
        "",
        "Rule: legitimate rows (label=1) are expanded with www-prefix and",
        "trailing-slash variants (v0-v3). Phishing rows pass through",
        "unchanged — they are already form-diverse.",
        "",
        f"  Input rows            : {stats['input_rows']}",
        f"    legit               : {stats['legit_input']}",
        f"    phishing            : {stats['phish_input']}",
        f"  Output rows           : {stats['output_rows']}",
        f"    legit               : {stats['legit_output']}",
        f"    phishing            : {stats['phish_output']}",
        f"  Mean variants/legit   : {stats['mean_variants_per_legit']:.2f}",
        f"  Unique output URLs    : {stats['unique_output_urls']}",
        f"  Duplicate output URLs : {stats['duplicate_output_urls']}",
        "",
        "Class balance AFTER augmentation:",
        f"  phishing rate = {stats['phish_output']/stats['output_rows']:.4f}",
        "=" * 70,
    ]
    report = "\n".join(lines)
    REPORT_PATH.write_text(report, encoding="utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(report)
    print(f"\nAugmented dataset: {OUT_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
