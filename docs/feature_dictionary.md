# Feature Dictionary — URL-Text Extractor (Phase 4)

**Module:** `src/features/url_features.py`
**Contract:** `FEATURE_COLUMNS` — 32 features, fixed order. The same function
serves training, benchmark test, recent-test and Streamlit inference.

## Input normalisation (applies to every feature)

1. Strip leading/trailing whitespace.
2. If no `scheme://` is present, prepend `https://` — so `example.com` and
   `https://example.com` produce identical vectors.
3. All character counts run on this normalised string; structural features
   come from `urllib.parse.urlparse` on the same string.

## Features

| # | Feature | Type | Definition |
|---|---------|------|------------|
| 1 | `url_length` | int | Characters in the normalised URL string. |
| 2 | `num_dots` | int | Count of `.` in the URL. |
| 3 | `num_hyphens` | int | Count of `-`. |
| 4 | `num_underscores` | int | Count of `_`. |
| 5 | `num_slashes` | int | Count of `/`. |
| 6 | `num_question_marks` | int | Count of `?`. |
| 7 | `num_equals` | int | Count of `=`. |
| 8 | `num_ampersands` | int | Count of `&`. |
| 9 | `num_at_signs` | int | Count of `@` (userinfo/host confusion signal). |
| 10 | `num_percent` | int | Count of `%` (percent-encoding). |
| 11 | `num_digits` | int | Count of ASCII digits `0-9`. |
| 12 | `digit_ratio` | float | `num_digits / url_length`. |
| 13 | `letter_count` | int | Count of ASCII letters `A-Za-z`. |
| 14 | `letter_ratio` | float | `letter_count / url_length`. |
| 15 | `num_special_chars` | int | Count of chars that are not ASCII alphanumeric. |
| 16 | `is_https` | int | 1 if scheme is `https`. *A feature only — HTTPS is not proof of legitimacy.* |
| 17 | `has_port` | int | 1 if an explicit port is present. |
| 18 | `has_userinfo` | int | 1 if `user[:pass]@` appears before the host. |
| 19 | `has_www` | int | 1 if hostname starts with `www.`. |
| 20 | `hostname_length` | int | Characters in the hostname (no port/userinfo). |
| 21 | `num_hostname_labels` | int | Dot-separated labels in the hostname. |
| 22 | `num_subdomains` | int | `max(num_hostname_labels - 2, 0)` — convention matched to PhiUSIIL (`www.uni-mainz.de` → 1). |
| 23 | `tld_length` | int | Length of the last hostname label (e.g. `com` → 3, `uk` → 2). |
| 24 | `is_ip_host` | int | 1 if hostname is an IPv4/IPv6 literal. |
| 25 | `path_length` | int | Characters in the URL path. |
| 26 | `path_depth` | int | Count of `/` in the path. |
| 27 | `query_length` | int | Characters in the query string. |
| 28 | `num_params` | int | Number of non-empty `&`-separated query parameters. |
| 29 | `fragment_length` | int | Characters in the `#fragment`. |
| 30 | `longest_hostname_label` | int | Longest dot-separated hostname label. |
| 31 | `longest_path_segment` | int | Longest `/`-separated path segment. |
| 32 | `hostname_digit_ratio` | int→float | Digits in hostname ÷ hostname length. |

## Encoding decisions

- **No categorical features in the final vector.** Raw `TLD`/`Domain` strings
  are intermediates only. `tld_length` captures TLD signal numerically;
  if TLD identity proves useful, a documented encoding can be added in
  Phase 5 without changing the extractor contract (it would be a new column).
- All values are `int`/`float`, never NaN — Random-Forest-ready.

## Robustness

- `extract_features("")` → all-zero vector (no crash).
- Garbage like `ht tp://bad url` → safe fallback parse; `validate_url_input`
  rejects whitespace input in the UI before extraction.
- `urlparse` exceptions are caught; output stays schema-consistent.

## Relationship to PhiUSIIL columns

Our features are **reimplemented**, not copied. Validation against the
dataset's retained columns (`reports/feature_validation.txt`, 20k sample):

| Agreement | Features |
|-----------|----------|
| ~99.5–100% | `hostname_length`, `is_ip_host`, `tld_length`, `num_subdomains`, `num_digits`, `num_equals`, `num_question_marks`, `is_https` |
| ~79–99% | `digit_ratio`, `num_ampersands` (minor denominator/convention diffs) |
| Poor/ambiguous upstream | `url_length` (upstream length convention inconsistent), `letter_count`/`letter_ratio`, `num_special_chars` (upstream appears computed on a scheme/`www.`-stripped, last-char-truncated string — ~95% agreement under that hypothesis, not exactly reproducible) |

Conclusion: where upstream definitions are clear we agree; where they are
ambiguous we use our own clearly-documented definitions — identical logic
for training and inference, which is what the app requires.
