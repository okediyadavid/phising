"""URL-text-only feature extraction (Phase 4).

This module is the SINGLE source of truth for feature computation. The same
function is used for:

* training data  (``src/models/train_model.py``, Phase 5)
* benchmark test data
* recent evaluation data
* URLs submitted through the Streamlit app (Phase 8)

Guarantees:

* **No network access** — only ``urllib.parse`` string operations are used.
  A submitted URL is never visited, fetched, resolved or scanned.
* **Deterministic** — same input string always produces the same feature
  vector, on any machine, with no learned statistics or external data.
* **Fixed schema** — ``extract_features`` always returns the same columns in
  ``FEATURE_COLUMNS`` order.
* **Robust** — malformed inputs degrade to zero/NaN-safe values instead of
  raising, so the app never crashes on bad user input.

Input normalisation (documented, applies everywhere):

* leading/trailing whitespace is stripped;
* if the string has no ``scheme://`` prefix, ``https://`` is prepended for
  parsing — so ``example.com`` and ``https://example.com`` produce identical
  features. All *count* features are computed on this normalised string.
"""

from __future__ import annotations

import math
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature schema — ORDER IS PART OF THE MODEL CONTRACT.
# Do not reorder or rename without retraining and updating the model metadata.
# ---------------------------------------------------------------------------

FEATURE_COLUMNS: list[str] = [
    # --- URL-level character statistics (computed on normalised string) ---
    "url_length",
    "num_dots",
    "num_hyphens",
    "num_underscores",
    "num_slashes",
    "num_question_marks",
    "num_equals",
    "num_ampersands",
    "num_at_signs",
    "num_percent",
    "num_digits",
    "digit_ratio",
    "letter_count",
    "letter_ratio",
    "num_special_chars",
    # --- Structural / parsed-URL features ---
    "is_https",
    "has_port",
    "has_userinfo",
    "has_www",
    "hostname_length",
    "num_hostname_labels",
    "num_subdomains",
    "tld_length",
    "is_ip_host",
    "path_length",
    "path_depth",
    "query_length",
    "num_params",
    "fragment_length",
    # --- Component-length risk features ---
    "longest_hostname_label",
    "longest_path_segment",
    "hostname_digit_ratio",
]

# Characters counted as "special": anything not ASCII alphanumeric.
_SPECIAL_RE = re.compile(r"[^A-Za-z0-9]")
_DIGIT_RE = re.compile(r"[0-9]")
_LETTER_RE = re.compile(r"[A-Za-z]")

# Conservative maximum URL length (browser/IE historical limit).
MAX_URL_LENGTH = 2083


def normalise_url(url: str) -> str:
    """Return the canonical working string used for ALL feature computation.

    Strips whitespace and prepends ``https://`` when no scheme is present.
    """
    s = (url or "").strip()
    if not s:
        return ""
    if "://" not in s:
        s = "https://" + s
    return s


def is_ip_host(hostname: str) -> bool:
    """True if the hostname is an IPv4/IPv6 literal."""
    if not hostname:
        return False
    # IPv6 literals are wrapped in brackets by urlparse.
    h = hostname.strip("[]")
    parts = h.split(".")
    if len(parts) == 4:
        try:
            return all(0 <= int(p) <= 255 and p.isdigit() for p in parts)
        except ValueError:
            return False
    return ":" in h  # IPv6


def _safe_parse(url: str):
    """urlparse wrapper that never raises on malformed input."""
    try:
        return urlparse(url)
    except Exception:
        # Last-resort: treat the whole string as a path so callers still get
        # consistent (mostly-zero) structural features.
        return urlparse("https://invalid.invalid/" + url.replace("/", "_"))


def extract_features(url: str) -> dict:
    """Extract the full feature vector for one URL string.

    Parameters
    ----------
    url : str
        Raw URL text. May be malformed; never triggers network access.

    Returns
    -------
    dict
        ``{feature_name: value}`` in ``FEATURE_COLUMNS`` order.
        All values are int/float (never NaN) so the vector is RF-ready.
    """
    norm = normalise_url(url)
    parsed = _safe_parse(norm) if norm else None

    # ----- character counts on the normalised string ---------------------
    if norm:
        url_length = len(norm)
        num_dots = norm.count(".")
        num_hyphens = norm.count("-")
        num_underscores = norm.count("_")
        num_slashes = norm.count("/")
        num_question_marks = norm.count("?")
        num_equals = norm.count("=")
        num_ampersands = norm.count("&")
        num_at_signs = norm.count("@")
        num_percent = norm.count("%")
        digits = _DIGIT_RE.findall(norm)
        num_digits = len(digits)
        letters = _LETTER_RE.findall(norm)
        letter_count = len(letters)
        specials = _SPECIAL_RE.findall(norm)
        num_special_chars = len(specials)
        digit_ratio = num_digits / url_length if url_length else 0.0
        letter_ratio = letter_count / url_length if url_length else 0.0
    else:
        url_length = num_dots = num_hyphens = num_underscores = 0
        num_slashes = num_question_marks = num_equals = 0
        num_ampersands = num_at_signs = num_percent = 0
        num_digits = letter_count = num_special_chars = 0
        digit_ratio = letter_ratio = 0.0

    # ----- parsed components ---------------------------------------------
    if parsed is None:
        is_https = has_port = has_userinfo = has_www = 0
        hostname_length = num_hostname_labels = num_subdomains = 0
        tld_length = is_ip = 0
        path_length = path_depth = query_length = num_params = 0
        fragment_length = 0
        longest_hostname_label = longest_path_segment = 0
        hostname_digit_ratio = 0.0
    else:
        scheme = (parsed.scheme or "").lower()
        is_https = int(scheme == "https")
        hostname = (parsed.hostname or "").lower()
        try:
            has_port = int(parsed.port is not None)
        except ValueError:
            has_port = 0
        has_userinfo = int(parsed.username is not None or parsed.password is not None)
        has_www = int(hostname.startswith("www."))
        is_ip = int(is_ip_host(hostname))

        hostname_length = len(hostname)
        labels = [l for l in hostname.split(".") if l != ""]
        num_hostname_labels = len(labels)
        # Convention matched to PhiUSIIL: www.uni-mainz.de -> 1 subdomain.
        num_subdomains = max(num_hostname_labels - 2, 0)
        tld_length = len(labels[-1]) if labels else 0

        path = parsed.path or ""
        path_length = len(path)
        path_depth = path.count("/")  # e.g. "/a/b/" -> 3 slashes incl. leading
        query = parsed.query or ""
        query_length = len(query)
        num_params = len([p for p in query.split("&") if p != ""]) if query else 0
        fragment = parsed.fragment or ""
        fragment_length = len(fragment)

        longest_hostname_label = max((len(l) for l in labels), default=0)
        segments = [s for s in path.split("/") if s != ""]
        longest_path_segment = max((len(s) for s in segments), default=0)
        host_digits = len(_DIGIT_RE.findall(hostname))
        hostname_digit_ratio = host_digits / hostname_length if hostname_length else 0.0

    return {
        "url_length": int(url_length),
        "num_dots": int(num_dots),
        "num_hyphens": int(num_hyphens),
        "num_underscores": int(num_underscores),
        "num_slashes": int(num_slashes),
        "num_question_marks": int(num_question_marks),
        "num_equals": int(num_equals),
        "num_ampersands": int(num_ampersands),
        "num_at_signs": int(num_at_signs),
        "num_percent": int(num_percent),
        "num_digits": int(num_digits),
        "digit_ratio": float(digit_ratio),
        "letter_count": int(letter_count),
        "letter_ratio": float(letter_ratio),
        "num_special_chars": int(num_special_chars),
        "is_https": int(is_https),
        "has_port": int(has_port),
        "has_userinfo": int(has_userinfo),
        "has_www": int(has_www),
        "hostname_length": int(hostname_length),
        "num_hostname_labels": int(num_hostname_labels),
        "num_subdomains": int(num_subdomains),
        "tld_length": int(tld_length),
        "is_ip_host": int(is_ip),
        "path_length": int(path_length),
        "path_depth": int(path_depth),
        "query_length": int(query_length),
        "num_params": int(num_params),
        "fragment_length": int(fragment_length),
        "longest_hostname_label": int(longest_hostname_label),
        "longest_path_segment": int(longest_path_segment),
        "hostname_digit_ratio": float(hostname_digit_ratio),
    }


def extract_features_batch(urls) -> pd.DataFrame:
    """Extract features for an iterable of URL strings.

    Returns a DataFrame with exactly ``FEATURE_COLUMNS`` columns, in order.
    """
    rows = [extract_features(u) for u in urls]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def validate_url_input(url: str) -> tuple[bool, str]:
    """Lightweight input validation for the Streamlit UI.

    Returns ``(is_acceptable, message)``. This is intentionally permissive —
    the extractor handles malformed input safely; validation only rejects
    empty/absurd input early for a better user experience.
    """
    if url is None or not str(url).strip():
        return False, "Please enter a URL."
    s = str(url).strip()
    if len(s) > MAX_URL_LENGTH:
        return False, f"URL is too long (max {MAX_URL_LENGTH} characters)."
    if any(c.isspace() for c in s):
        return False, "URL contains whitespace — please check the input."
    return True, "ok"
