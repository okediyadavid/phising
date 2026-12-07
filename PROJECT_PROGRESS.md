# Project Progress — Phishing URL Detection and Explainability System

Academic CS project: Random Forest + SHAP + Streamlit, URL-text-only features,
PhiUSIIL dataset (UCI ID 967). This file tracks phase status per the
implementation brief.

Legend: ✅ done · 🚧 in progress · ⬜ pending · ⚠️ blocked (needs owner input)

| Phase | Description | Status |
|-------|-------------|--------|
| 1 | Repository setup & dataset acquisition | ✅ |
| 2 | Dataset understanding, cleaning & preparation | ✅ |
| 3 | Recent dataset collection (OpenPhish + Tranco) | ✅ (see caveats) |
| 4 | URL feature engineering | ✅ |
| 5 | Random Forest training & tuning | ✅ |
| 6 | SHAP explainability | ✅ |
| 7 | Model evaluation | ✅ |
| 8 | Streamlit application | ✅ |
| 9 | System testing & QA | ⬜ |
| 10 | User acceptance testing | ⬜ |
| 11 | UML & system documentation | ⬜ |
| 12 | Public cloud deployment | ⬜ |

---

## Phase 1 — Repository setup and dataset acquisition ✅

**Completed 2026-12-06.**

- Repository structure created under `phishing-url-detection/` (incl. `src/utils/`,
  `docs/`, `deployment/`, `reports/documentation/` added for later phases).
- Python venv (`.venv`, Python 3.14.6); dependencies pinned in `requirements.txt`.
- Dataset downloaded via `ucimlrepo` (UCI ID 967) → `data/raw/phiusiil_original.csv`.
- Verified actual dimensions: **235,795 rows × 55 columns** (54 features + `label`).
- Inspection report: `reports/dataset_inspection.txt`.
  - No missing values; 0 fully duplicated rows; 425 duplicate URL values
    (235,370 unique URLs).
  - Class distribution: label 0 (phishing) = 100,945 (42.81%),
    label 1 (legitimate) = 134,850 (57.19%).
- Label mapping preserved: **1 = legitimate, 0 = phishing**.
- `.gitignore` excludes venv, caches, `.env`, raw/processed data, model artifacts.
- Tests: `pytest tests/` → 5 passed.
- Git initialized; initial commit `b2b777f`.

**Acceptance criteria:** all Phase 1 deliverables met. Dataset file is NOT committed.

---

## Phase 2 — Dataset understanding, cleaning & preparation ✅

**Completed 2026-12-06.**

- Feature eligibility audit: `docs/feature_eligibility.md` — all 55 columns
  classified (15 URL-STRING features retained; 4 LEARNED-STATISTIC, 4 UNCLEAR
  and 28 WEBPAGE + 1 page-text column excluded; owner chose Option b:
  deterministic URL-text features only).
- Cleaning script: `src/data/clean_dataset.py` →
  `data/processed/phiusiil_cleaned.csv` (235,370 rows × 19 cols).
- Cleaning report: `reports/cleaning_report.txt`.
  - Removed: 425 duplicate-URL rows (all phishing); 0 missing URLs;
    0 invalid labels; **0 conflicting labels** for identical URLs.
  - Class distribution after cleaning: phishing 100,520 (42.72%),
    legitimate 134,850 (57.28%).
  - Domain stats: 220,086 unique domains; only 5,251 domains have >1 URL
    (max 1,192 — ipfs.io). Domain-level leakage risk is small but nonzero;
    Phase 5 split will account for it.
- Data dictionary: `docs/data_dictionary.md`.
- Tests: `tests/test_cleaning.py` — 9 tests, all passing (21 total suite).

**Acceptance criteria:** met. Cleaned dataset, script, dictionary, eligibility
report, cleaning report and tests all exist and were run for real.

---

## Phase 3 — Recent dataset collection ✅ (with documented caveats)

**Completed 2026-12-06.**

- `src/data/openphish.py` — OpenPhish ingestion module. Public **community
  feed** used (academic access NOT granted — module supports it via env vars,
  no code change needed). Raw feed preserved in `data/raw/`.
  **300 phishing URLs** collected 2026-12-06.
- `src/data/tranco.py` — downloaded Tranco top-1M list, kept top 100,000
  domains, built `https://{domain}/` legitimate-candidate URLs.
- `src/data/recent_dataset.py` — merged sources, deduplicated, removed
  benchmark overlap (9 exact-URL + 73 domain matches).
- Output: `data/processed/recent_dataset.csv` — **100,217 rows**
  (297 phishing / 99,920 legitimate candidates), 100,190 unique domains.
- Reports: `reports/recent_data_report.txt`,
  `docs/labelling_methodology.md` (Tranco "candidate" labelling caveat and
  class-imbalance warning documented).
- Tests: `tests/test_recent_data.py` — 7 tests, all passing.

**Caveats (documented, not hidden):**
- OpenPhish *academic* feed still pending owner access; community feed used.
- Tranco labels are "legitimate candidates," not verified-legitimate.
- Recent set is ~99.7% legitimate → evaluation must emphasise per-class
  metrics / FPR, not accuracy.
- Recent phishing snapshot is small (297 URLs).

**Acceptance criteria:** met for what access permits; academic-feed upgrade
remains an owner-action item.

---

## Phase 4 — URL feature engineering ✅

**Completed 2026-12-06.**

- `src/features/url_features.py` — single-source extractor, 32 features
  (`FEATURE_COLUMNS`, fixed order = model contract). No network access;
  deterministic; NaN-safe; handles malformed/empty/None input.
- Input normalisation documented: strip whitespace, prepend `https://` when
  scheme missing (so `example.com` ≡ `https://example.com`).
- `docs/feature_dictionary.md` — every feature defined, encoding decisions,
  robustness notes.
- `src/features/validate_against_phiusiil.py` →
  `reports/feature_validation.txt` — 20k-sample comparison vs dataset columns:
  structural counts agree ~99.5–100%; upstream `url_length`/letter/special
  conventions proven ambiguous (~0–95% agreement) → confirms decision to use
  our own extractor for both training and inference.
- `reports/example_feature_output.csv` — example extraction output.
- Tests: `tests/test_features.py` — 18 tests (schema, order, normalisation,
  IP/userinfo/params/long-component edge cases, empty/garbage/Unicode/5000-char
  URLs, input validation). Suite total: **39 passed**.

**Acceptance criteria:** met — extractor, dictionary, report, tests and
example output all exist and were executed for real.

---

## Phase 5 — Random Forest training & tuning ✅

**Completed 2026-12-06.**

- `src/models/prepare_features.py` — extracted all 32 features for
  235,370 benchmark + 100,217 recent URLs (~30k URLs/s); cached to
  `data/processed/features_{benchmark,recent}.csv.gz`.
- `src/models/train_model.py`:
  - **Domain-aware split**: `GroupShuffleSplit` by `Domain`, 80/20,
    seed=42 → 188,738 train / 46,632 test, **zero domain overlap**,
    test phishing rate 0.42265 (≈ overall 0.4271, within tolerance).
  - **GridSearchCV**: 32 combos × 3 folds, scoring=roc_auc, n_jobs=-1,
    278s. Test set never touched during tuning.
  - **Best params**: `n_estimators=100, max_depth=20,
    min_samples_split=5, min_samples_leaf=2, max_features='sqrt',
    class_weight=None` → **CV ROC-AUC 0.9985**.
  - Train ROC-AUC 0.9988 (train only; benchmark test eval = Phase 7).
- Saved: `models/rf_phishing.joblib` (git-ignored),
  `models/model_metadata.json` (committed), split assignment
  `data/processed/split_assignment.csv.gz`, CV results
  `reports/metrics/tuning_results.csv`, report `reports/metrics/training_report.txt`.
- Tests: `tests/test_model.py` — 6 tests (load, schema, predict, proba
  sums to 1, classes order, non-constant). Suite total: **45 passed**.

**Notable finding (documented, not a bug):** PhiUSIIL labels reflect
phishing *usage*, not domain respectability — e.g. `docs.google.com`
phishing-form URLs are label 0. A bare `https://www.google.com/` is
therefore classified phishing. URL-only features cannot distinguish
"legit page on a host that also serves phishing" — a stated limitation.

**Acceptance criteria:** met — model trained for real, tuned via CV,
saved, reloadable, reproducible (fixed seed + metadata).

---

## Phase 6 — SHAP explainability ✅

**Completed 2026-12-06.**

- Installed `shap==0.54.1` (numba-free install on Python 3.14).
- `src/explainability/shap_explainer.py`:
  - `shap.TreeExplainer` (exact Shapley values, no background data needed).
  - `explain_url()` / `explain_feature_row()` return prediction,
    probabilities, base rate, top-k contributions with direction
    ("toward/away from" predicted class) and plain-language descriptions.
  - Explains the **predicted class** probability — semantics documented.
  - `explanation_additivity_check()` verifies base_rate + ΣSHAP = predicted
    probability (errors ~1e-16, machine precision).
- `reports/explainability_report.txt` — 4 example URLs explained;
  mean explanation time **~0.08 s/URL** (separate from inference).
- Tests: `tests/test_explainability.py` — 7 tests (schema, contribution
  structure, additivity, prediction-consistency, multiple URLs, timing).
  Suite total: **52 passed**.

**⚠️ CRITICAL dataset artifact discovered (must appear in dissertation):**
In PhiUSIIL, **100% of legitimate-labelled URLs start with `www.`**
(`has_www` mean = 1.0 for label 1 vs 0.415 for label 0). The legitimate
corpus appears www-canonicalised. Consequences:
- The model treats `has_www` as a near-perfect legitimate signal.
- Tranco candidates (`https://domain`, no www) are classified phishing at
  ~100% rate — a **covariate shift**, not model failure on in-distribution
  data (benchmark test: 99.83% accuracy, phishing recall 99.6%).
- Phase 7 must report this honestly; the app should warn users that
  URL-form differences (e.g. missing `www.`) can flip predictions.

**Acceptance criteria:** met.

---

## Phase 7 — Model evaluation ✅

**Completed 2026-12-06.** (`src/evaluation/evaluate.py`)

### Benchmark test set (untouched, domain-separated holdout, n=46,632)

| Metric | Value |
|--------|-------|
| Accuracy | **0.9983** |
| Precision (phishing) | 0.9997 |
| Recall (phishing) | 0.9962 |
| F1 (phishing) | 0.9980 |
| FPR (legit flagged) | 0.0002 |
| ROC-AUC | **0.9989** |
| Confusion | TP=19,634 FP=5 TN=26,918 FN=75 |

Figures: `reports/figures/benchmark_{confusion_matrix,roc_curve}.png`.

### Recent dataset (n=100,217: 297 OpenPhish + 99,920 Tranco candidates)

| Metric | Value |
|--------|-------|
| Accuracy | 0.0030 |
| Recall (phishing) | 1.0000 |
| FPR (legit flagged) | **1.0000** |
| ROC-AUC | 0.4751 |

**Root cause fully diagnosed** (shift diagnostic in
`reports/metrics/evaluation_report.txt`): benchmark legit URLs are
uniformly `https://www.<domain>` with EMPTY path — `has_www`=1.0 and
`path_length`=0 for 100% of them. Tranco candidates are
`https://<domain>/`. Same domains rewritten to benchmark form
(`https://www.<domain>`, no path) drop the phishing-flag rate from
**100% → 0.4%**. The model is not broken; it learned the exact URL
*form* of the legit corpus. This is the dissertation's key honest
limitation: URL-form sensitivity + Tranco labelling caveats.

### Inference timing (60 URLs, this machine)

- Feature extraction: ~0.08 ms
- Model prediction: ~20 ms
- SHAP explanation: ~50 ms
- **Total ≈ 70–75 ms per URL**

### Artifacts

`reports/metrics/evaluation_report.txt`, `metrics_summary.{csv,json}`,
`reports/figures/*.png`, `tests/test_evaluation.py` (4 tests).
Suite total: **56 passed**.

**Acceptance criteria:** met — real metrics on untouched test + recent
data, figures generated, timing measured, no invented results.

---

## Phase 8 — Streamlit application ✅

**Completed 2026-12-06.** (`app.py`, streamlit==1.68.0)

Three sidebar pages:

- **Analyse a URL** — text input → `validate_url_input` → feature
  extraction → RF prediction + probabilities → SHAP top-10 bar chart +
  contribution table + technical-details expander. Errors shown as clean
  `st.error`, never stack traces.
- **Evaluation summary** — real metrics from `metrics_summary.json`
  (benchmark + recent + timing) and embedded confusion-matrix/ROC figures,
  with the covariate-shift warning displayed.
- **About & limitations** — model info from `model_metadata.json`, label
  mapping, known limitations (URL-form sensitivity, no reputation data,
  static model, not a security guarantee).

Safety notice is rendered on **every** page (sidebar) and again on the
About page. The app performs zero network requests to submitted URLs —
verified by design: only `urllib.parse` string ops + local model files.

Verified: `streamlit run app.py` serves HTTP 200 on :8501; `import app`
clean; full pipeline exercised via the same functions the tests cover.

**Acceptance criteria:** met for local run. Deployment = Phase 12.

---

## Enhancement — URL-form augmentation & batch analysis (post-Phase 8)

**Completed 2026-12-06.** Addresses the two biggest limitations found in
Phases 6–7: (1) the model's dependence on URL *form* (`www.` canonicalisation
artifact), and (2) single-URL-only analysis in the app.

### Dataset augmentation — `src/data/augment_dataset.py`

- Legit URLs in PhiUSIIL are 100% `https://www.<domain>` with empty path —
  the model keyed on URL *form*, not content. Augmentation adds **4 URL-form
  variants per legit URL** (v0 `www.` canonical, v1 bare domain, v2 bare +
  trailing slash, v3 bare + `index.html`), all labelled legitimate;
  phishing URLs unchanged. Output: `phiusiil_augmented.csv` —
  **639,920 rows**, phishing rate 0.157.
- `src/models/prepare_features.py` extended: `--dataset augmented` extracts
  features → `features_augmented.csv.gz` (639,920 × 32).
- `src/models/train_model.py --dataset augmented` retrains with the same
  domain-aware `GroupShuffleSplit` + GridSearchCV pipeline → **rf-v2.0**.

### rf-v2.0 results (vs rf-v1.0)

| Metric | v1.0 benchmark | v2.0 benchmark | v1.0 recent | v2.0 recent |
|--------|---------------|----------------|-------------|-------------|
| Accuracy | 0.9983 | 0.9933 | 0.0030 | **0.9943** |
| Phishing recall | 0.9962 | 0.9644 | 1.0000 | 0.9024 |
| FPR (legit flagged) | 0.0002 | 0.0015 | **1.0000** | **0.0055** |
| ROC-AUC | 0.9989 | 0.9936 | 0.4751 | **0.9886** |

- Benchmark test set grew to n=127,587 (augmented holdout); slight in-
  distribution metric cost (recall 0.996→0.964) is the price of form-
  robustness — an honest, documented trade-off.
- **Recent-data FPR collapsed 1.0000 → 0.0055**; shift diagnostic now shows
  ~0.3–0.6% flag rate across ALL URL forms (was 100% for bare-domain form).
  The covariate shift is essentially eliminated.
- Best params: n_estimators=200, max_depth=20, min_samples_split=2,
  min_samples_leaf=2, max_features='sqrt'; CV ROC-AUC 0.9934.
- Inference: ~213 ms/URL total (SHAP dominates at ~184 ms on the larger
  ensemble) — still well within interactive limits.

### App update — batch analysis

- `app.py` "Analyse URLs" page now supports: single URL, **multi-URL text
  area**, and **CSV upload** (url column auto-detected); results table with
  per-URL prediction, P(phishing), top SHAP driver; expandable per-URL
  explanation. Single-URL deep-dive (chart + table) retained.

### Verification

- `pytest tests/` → **56 passed**.
- `src/evaluation/evaluate.py` now reads model version from
  `model_metadata.json` (report correctly shows rf-v2.0).
- Artifacts: `reports/metrics/evaluation_report.txt`,
  `reports/metrics/training_report.txt`, `reports/figures/*.png` regenerated.

**Status:** complete. Remaining: Phases 9–11 (QA/UAT/docs) and Phase 12
(Streamlit Cloud deployment — requires owner's GitHub sign-in).
