# Recent Data Collection & Labelling Methodology

**Phase:** 3 · **Collection date:** 2026-12-06

This document describes how the recent evaluation dataset was built, what each
label means, and the known limitations. It exists so the labelling procedure
is defensible and auditable — nothing here is silently assumed.

## Sources

| Source | Role | Access status |
|--------|------|---------------|
| **OpenPhish** | Recent phishing URLs (label 0) | Public **community feed** used (`https://openphish.com/feed.txt`). The **academic feed** requires approved access — NOT yet granted. The ingestion module supports it via `OPENPHISH_FEED_URL` / `OPENPHIS_API_KEY` env vars; swapping feeds requires no code change. |
| **Tranco** | Legitimate URL *candidates* (label 1) | Public top-1M domain list downloaded 2026-12-06; top 100,000 domains used. |

## OpenPhish procedure

1. `src/data/openphish.py` downloads the feed text and saves the raw file to
   `data/raw/openphish_feed_<date>.txt` (raw preserved).
2. `parse_openphish_text()` keeps one-URL-per-line entries; non-URL lines are
   skipped and counted (0 skipped on 2026-12-06).
3. Each URL is labelled `0` (phishing) — consistent with the UCI mapping.
4. `collection_date` records when the feed was fetched.
5. The URLs are **data only** — the system never visits them.

**Result (2026-12-06):** 300 phishing URLs parsed → 297 retained in the final
recent dataset after dedup/overlap removal.

**Limitation:** the community feed is a small snapshot (~300 URLs) of what
OpenPhish observed recently; it is not a random sample of all phishing and
does not include timestamps per URL. When academic access is granted, the
same pipeline ingests the larger academic feed unchanged.

## Tranco procedure

1. `src/data/tranco.py` downloads `https://tranco-list.eu/top-1m.csv.zip`
   (daily-updated ranking aggregated from TLS/HTTP popularity lists) and keeps
   the top 100,000 domains. Raw list saved to `data/raw/`.
2. For each domain we construct exactly one URL: `https://{domain}/`
   (bare origin — no deep paths, query strings, or credentials).
3. Each record is labelled `1` = **legitimate candidate** with
   `source="tranco"` and its `tranco_rank`.

### Why "candidate" and not "verified legitimate"

A high Tranco rank shows a domain is *popular*, which correlates with
legitimacy but does **not prove** it:

- Popular domains can host phishing under specific paths (we mitigate this
  partially by using only the bare origin, but even `https://popular.com/`
  could in principle redirect or serve different content per visitor).
- Tranco reflects ranking popularity, not content vetting.
- We do **not** visit the URLs to verify them (project rule), so labelling
  relies on the documented assumption that top-ranked domains are predominantly
  legitimate.

This uncertainty is a stated limitation of the recent-data evaluation, not a
hidden one. Results on this subset should be reported as "performance on
Tranco-sampled legitimate candidates," not "verified-legitimate URLs."

## Recent dataset assembly (`src/data/recent_dataset.py`)

- Combines `openphish_parsed_*.csv` + `tranco_candidates_*.csv`.
- Removes unusable URLs, duplicate URLs (1 removed), and label conflicts (0).
- **Benchmark separation:** removes any recent URL whose *exact normalised URL*
  or *domain* already appears in `phiusiil_cleaned.csv` (9 exact + 73 domain
  overlaps removed) — prevents domain-level leakage into evaluation.
- Output: `data/processed/recent_dataset.csv`
  columns `url, label, source, collection_date`.

## Result summary (2026-12-06)

| Metric | Value |
|--------|-------|
| Final rows | 100,217 |
| Phishing (label 0) | 297 (0.30%) |
| Legitimate candidates (label 1) | 99,920 (99.70%) |
| Unique domains | 100,190 |
| Collection date | 2026-12-06 |

⚠️ **Severe class imbalance:** the recent set is ~99.7% legitimate because the
OpenPhish community feed snapshot is small. Benchmark-vs-recent comparisons
must therefore emphasise **false-positive rate / precision on phishing** and
per-class metrics, not raw accuracy (a constant "legitimate" classifier would
score ~99.7%).

## Rules honoured

- No submitted/source URL was ever visited, fetched or parsed as a webpage.
- Features for evaluation will be computed by the same URL-text extractor as
  training (Phase 4) — identical names and order.
- The recent set is evaluation-only; it is never used for training or tuning.
