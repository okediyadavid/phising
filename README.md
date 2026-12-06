# An Explainable AI-Powered System for Detecting Phishing Websites Using Random Forest

An academic Computer Science project that detects phishing websites from
URL text alone, using a **Random Forest** classifier explained with **SHAP**
and served through a **Streamlit** web interface.

> **Status:** Phases 1–5 complete (dataset, cleaning, recent data,
> features, trained Random Forest). See `PROJECT_PROGRESS.md`. SHAP
> explainability, evaluation and the Streamlit interface are next.

## Project objectives

- Detect phishing vs. legitimate websites using **URL-only features**.
- Train a **Random Forest** classifier (no other algorithms).
- Explain predictions with **SHAP** values.
- Expose the system through a **Streamlit** interface where a user submits
  a URL as text.
- The application must **never** visit, fetch, crawl or open a submitted URL.

## Technology stack

| Component      | Choice                                   |
|----------------|------------------------------------------|
| Language       | Python                                   |
| Classifier     | Random Forest (scikit-learn)             |
| Explainability | SHAP                                     |
| Interface      | Streamlit                                |
| Training env   | Local machine / Google Colab             |
| Deployment     | Public cloud hosting (later stage)       |

## Dataset

**PhiUSIIL Phishing URL Dataset** — UCI Machine Learning Repository,
dataset ID 967.

- Source: <https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset>
- Citation: Prasad, Chandra, et al. *PhiUSIIL: A diverse security profile
  empowered phishing URL detection framework based on similarity index and
  incremental learning* (2024). See the UCI page for the full BibTeX entry.

> ⚠️ **Feature-scope note:** PhiUSIIL contains features derived from both URL
> text **and** webpage source code (HTML, forms, redirects, etc.). This
> project is restricted to **URL-only** features, so not every dataset
> column is valid for us. Feature selection happens in a later stage; the
> original CSV is preserved untouched.

### Label encoding (per UCI documentation)

| Label | Meaning      |
|-------|--------------|
| `1`   | legitimate   |
| `0`   | phishing     |

## Repository structure

```
phishing-url-detection/
├── app.py                  # Streamlit interface (later stage)
├── requirements.txt        # Pinned Python dependencies
├── README.md
├── .gitignore              # Excludes venv, caches, data files, secrets
├── config/                 # Project configuration
├── data/
│   ├── raw/                # phiusiil_original.csv (not committed)
│   └── processed/          # Cleaned/feature-engineered data (not committed)
├── notebooks/              # Exploratory / training notebooks
├── src/
│   ├── data/               # download_dataset.py, inspect_dataset.py
│   ├── features/           # URL-only feature extraction (later stage)
│   ├── models/             # Random Forest training (later stage)
│   ├── explainability/     # SHAP explanations (later stage)
│   └── evaluation/         # Metrics (later stage)
├── tests/                  # pytest test suite
├── models/                 # Trained model artifacts (not committed)
└── reports/
    ├── figures/
    └── metrics/
```

## Environment setup

```bash
# 1. Clone / enter the project directory
cd phishing-url-detection

# 2. Create and activate a virtual environment
python -m venv .venv

# Windows (Git Bash)
source .venv/Scripts/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies (versions are pinned)
pip install -r requirements.txt
```

## Downloading the dataset

```bash
python src/data/download_dataset.py
```

The script downloads the dataset from UCI (ID 967), combines the feature and
target tables, and writes `data/raw/phiusiil_original.csv`. If the file
already exists it is skipped; pass `--force` to re-download.

```bash
python src/data/download_dataset.py --force   # re-download
```

## Inspecting the dataset

```bash
python src/data/inspect_dataset.py
```

Prints and saves a full inspection report (dimensions, columns, dtypes,
missing values, duplicates, class distribution, target values, samples) to
`reports/dataset_inspection.txt`. No records are modified.

## Cleaning the dataset (Phase 2)

```bash
python src/data/clean_dataset.py
```

Writes `data/processed/phiusiil_cleaned.csv` (unique URLs, valid labels,
URL-only feature columns) and `reports/cleaning_report.txt`. Feature
eligibility rationale: `docs/feature_eligibility.md`; column meanings:
`docs/data_dictionary.md`.

## Recent dataset collection (Phase 3)

```bash
python src/data/openphish.py     # phishing URLs (community feed)
python src/data/tranco.py        # top-100k legitimate candidates
python src/data/recent_dataset.py  # merge, dedupe, remove benchmark overlap
```

Outputs `data/processed/recent_dataset.csv` and
`reports/recent_data_report.txt`. Labelling methodology and caveats:
`docs/labelling_methodology.md`.

## Feature extraction (Phase 4)

`src/features/url_features.py` computes 32 URL-text-only features — the same
function is used for training, evaluation and the app. See
`docs/feature_dictionary.md` for definitions. Validate against the dataset's
own columns with:

```bash
python src/features/validate_against_phiusiil.py --sample 20000
```

## Model training (Phase 5)

```bash
python src/models/prepare_features.py   # extract + cache feature matrices
python src/models/train_model.py        # domain-aware split + GridSearchCV + save
```

Trains `RandomForestClassifier` on URL-text features only. Split is by
domain group (no domain in both train/test). Best model saved to
`models/rf_phishing.joblib` with metadata in `models/model_metadata.json`;
reports in `reports/metrics/`.

## Running the tests

```bash
pytest tests/ -v
```

Tests verify that the dataset CSV exists, is non-empty, contains the
expected `URL` and `label` columns, and uses the documented labels
(`0` = phishing, `1` = legitimate).

## Data protection

- `data/raw/` and `data/processed/` are excluded via `.gitignore` — the
  dataset must **not** be pushed to a public repository.
- `.env` and secret files are ignored.
