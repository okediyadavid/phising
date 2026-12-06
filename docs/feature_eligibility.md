# Feature Eligibility Audit — PhiUSIIL (UCI ID 967)

**Phase:** 2 · **Date:** 2026-12-06 · **Auditor:** project agent (review required)

Every one of the 55 columns in `data/raw/phiusiil_original.csv` is classified
below. Classification criteria (per approved project scope and owner decision
"Option b" — deterministic URL-text features only):

- **URL-STRING** — computable deterministically from the URL text alone, with
  an unambiguous definition. Eligible for retention.
- **URL-STRING (raw)** — raw text columns from which features are derived.
  `URL` is the model input; `Domain`/`TLD` are extractor intermediates.
- **LEARNED-STATISTIC** — embeds statistics learned from the dataset or an
  external source (probabilities, similarity indices, character-distribution
  models). NOT reproducible from a single URL string at inference time.
  Excluded.
- **WEBPAGE** — requires fetching the page / parsing HTML / source code.
  Excluded (mandatory safety boundary).
- **UNCLEAR** — plausibly URL-derived but the definition is ambiguous enough
  that dataset values cannot be confidently reproduced. Excluded from the
  retained set; candidates for re-implementation in Phase 4 only if a precise,
  defensible definition is documented.

## Audit table

| # | Column | Type | Classification | Reason |
|---|--------|------|----------------|--------|
| 1 | `URL` | str | URL-STRING (raw) | Model input; every feature derives from it |
| 2 | `URLLength` | int | URL-STRING ✅ | Length of URL text |
| 3 | `Domain` | str | URL-STRING (raw) | Hostname component of URL |
| 4 | `DomainLength` | int | URL-STRING ✅ | Length of domain/hostname |
| 5 | `IsDomainIP` | int | URL-STRING ✅ | Whether host is an IP literal |
| 6 | `TLD` | str | URL-STRING (raw) | Top-level domain string; usable via encoding (Phase 4) |
| 7 | `URLSimilarityIndex` | float | LEARNED-STATISTIC ❌ | Similarity index vs. reference set (paper-specific statistic) |
| 8 | `CharContinuationRate` | float | UNCLEAR ⚠️ | "Longest contiguous sequences of similar characters" — definition of "similar" unspecified; cannot verify reproduction |
| 9 | `TLDLegitimateProb` | float | LEARNED-STATISTIC ❌ | Bayesian prior probability per TLD learned from corpus |
| 10 | `URLCharProb` | float | LEARNED-STATISTIC ❌ | Character-distribution probability model learned from corpus |
| 11 | `TLDLength` | int | URL-STRING ✅ | Length of TLD string |
| 12 | `NoOfSubDomain` | int | URL-STRING ✅ | Count of subdomain labels in hostname |
| 13 | `HasObfuscation` | int | UNCLEAR ⚠️ | "Obfuscation" definition not precisely specified for URL text |
| 14 | `NoOfObfuscatedChar` | int | UNCLEAR ⚠️ | Depends on undefined obfuscation criterion |
| 15 | `ObfuscationRatio` | float | UNCLEAR ⚠️ | Depends on undefined obfuscation criterion |
| 16 | `NoOfLettersInURL` | int | URL-STRING ✅ | Count of alphabetic chars |
| 17 | `LetterRatioInURL` | float | URL-STRING ✅ | Letters / URL length |
| 18 | `NoOfDegitsInURL` | int | URL-STRING ✅ | Count of digits (name typo preserved upstream) |
| 19 | `DegitRatioInURL` | float | URL-STRING ✅ | Digits / URL length (typo preserved) |
| 20 | `NoOfEqualsInURL` | int | URL-STRING ✅ | Count of `=` |
| 21 | `NoOfQMarkInURL` | int | URL-STRING ✅ | Count of `?` |
| 22 | `NoOfAmpersandInURL` | int | URL-STRING ✅ | Count of `&` |
| 23 | `NoOfOtherSpecialCharsInURL` | int | URL-STRING ✅ | Count of remaining special chars |
| 24 | `SpacialCharRatioInURL` | float | URL-STRING ✅ | Special-char ratio (typo preserved) |
| 25 | `IsHTTPS` | int | URL-STRING ✅ | Scheme is https. NOTE: used as a feature only — HTTPS alone is NOT proof of legitimacy |
| 26 | `LineOfCode` | int | WEBPAGE ❌ | HTML source line count |
| 27 | `LargestLineLength` | int | WEBPAGE ❌ | HTML source line length |
| 28 | `HasTitle` | int | WEBPAGE ❌ | Presence of `<title>` in HTML |
| 29 | `Title` | str | WEBPAGE ❌ | Page `<title>` text content |
| 30 | `DomainTitleMatchScore` | float | WEBPAGE ❌ | Domain↔title similarity (needs page) |
| 31 | `URLTitleMatchScore` | float | WEBPAGE ❌ | URL↔title similarity (needs page) |
| 32 | `HasFavicon` | int | WEBPAGE ❌ | Page favicon detection |
| 33 | `Robots` | int | WEBPAGE ❌ | robots meta tag |
| 34 | `IsResponsive` | int | WEBPAGE ❌ | Page responsiveness |
| 35 | `NoOfURLRedirect` | int | WEBPAGE ❌ | Observed redirects (needs fetching) |
| 36 | `NoOfSelfRedirect` | int | WEBPAGE ❌ | Self-redirect count (needs fetching) |
| 37 | `HasDescription` | int | WEBPAGE ❌ | Meta description tag |
| 38 | `NoOfPopup` | int | WEBPAGE ❌ | Popup count in page |
| 39 | `NoOfiFrame` | int | WEBPAGE ❌ | iframe count in page |
| 40 | `HasExternalFormSubmit` | int | WEBPAGE ❌ | External form action |
| 41 | `HasSocialNet` | int | WEBPAGE ❌ | Social-network links in page |
| 42 | `HasSubmitButton` | int | WEBPAGE ❌ | Submit button in page |
| 43 | `HasHiddenFields` | int | WEBPAGE ❌ | Hidden form fields |
| 44 | `HasPasswordField` | int | WEBPAGE ❌ | Password field in page |
| 45 | `Bank` | int | WEBPAGE ❌ | Bank-keyword presence in page |
| 46 | `Pay` | int | WEBPAGE ❌ | Payment-keyword presence in page |
| 47 | `Crypto` | int | WEBPAGE ❌ | Crypto-keyword presence in page |
| 48 | `HasCopyrightInfo` | int | WEBPAGE ❌ | Copyright info in page |
| 49 | `NoOfImage` | int | WEBPAGE ❌ | Image count in page |
| 50 | `NoOfCSS` | int | WEBPAGE ❌ | Stylesheet count in page |
| 51 | `NoOfJS` | int | WEBPAGE ❌ | Script count in page |
| 52 | `NoOfSelfRef` | int | WEBPAGE ❌ | Internal references in page |
| 53 | `NoOfEmptyRef` | int | WEBPAGE ❌ | Empty references in page |
| 54 | `NoOfExternalRef` | int | WEBPAGE ❌ | External references in page |
| 55 | `label` | int | TARGET | 0 = phishing, 1 = legitimate |

## Summary

| Classification | Count | Columns |
|----------------|-------|---------|
| URL-STRING (eligible numeric features) | 15 | `URLLength`, `DomainLength`, `IsDomainIP`, `TLDLength`, `NoOfSubDomain`, `NoOfLettersInURL`, `LetterRatioInURL`, `NoOfDegitsInURL`, `DegitRatioInURL`, `NoOfEqualsInURL`, `NoOfQMarkInURL`, `NoOfAmpersandInURL`, `NoOfOtherSpecialCharsInURL`, `SpacialCharRatioInURL`, `IsHTTPS` |
| URL-STRING (raw / inputs) | 3 | `URL` (input), `Domain`, `TLD` (extractor intermediates; `TLD` eligible for encoding in Phase 4) |
| LEARNED-STATISTIC (excluded) | 3 | `URLSimilarityIndex`, `TLDLegitimateProb`, `URLCharProb` |
| UNCLEAR (excluded for now) | 4 | `CharContinuationRate`, `HasObfuscation`, `NoOfObfuscatedChar`, `ObfuscationRatio` |
| WEBPAGE (excluded) | 28 | columns 26–54 above |
| TARGET | 1 | `label` |

## Important caveat for Phase 4

The cleaned dataset retains the 15 eligible numeric columns **for reference
and extractor validation only**. Phase 4 will implement its own URL-text
feature extractor (per the brief's candidate feature list), which may produce
a different schema. The final model will be trained on **our extractor's
output**, not on PhiUSIIL's precomputed columns — this guarantees the
Streamlit app uses identical feature logic at inference time. Where our
definitions overlap with PhiUSIIL's, retained columns allow us to sanity-check
our implementation against the dataset values.

## Sources

- UCI ML Repository, dataset 967 (variable table & description).
- Prasad & Chandra (2024), *PhiUSIIL: A diverse security profile empowered
  phishing URL detection framework…*, Computers & Security.
- Independent cross-check: IF3070/STEI-ITB course repository classification
  of the same dataset (URL-string vs page features).
