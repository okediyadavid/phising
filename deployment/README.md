# Deployment — Streamlit Community Cloud

Target: public URL on `*.streamlit.app`, deployed from the GitHub repo
`https://github.com/okediyadavid/phising` (branch `main`, file `app.py`).

## Why this works out of the box

- `app.py` sits at the repo root — Streamlit Cloud's default main file.
- `requirements.txt` is fully pinned and now includes `streamlit`, `shap`,
  `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib`.
- `models/rf_phishing.joblib` (~52 MB, rf-v2.0) is **committed to git** —
  Streamlit Cloud cannot read git-ignored files, so the model must be in the
  repo. GitHub warns above 50 MB but the 100 MB hard limit is not hit.
  It is loaded via a path relative to `app.py`, so it works in the cloud
  container unchanged.
- No dataset files are needed at runtime; `data/` stays git-ignored.
- No secrets, API keys or credentials are required or used.

## Steps (require the owner's GitHub login — cannot be automated)

1. Push the latest `main` branch to GitHub (done by the agent).
2. Go to <https://share.streamlit.io> and sign in **with GitHub**.
3. Click **"Create app"** → pick the `phising` repository → branch `main`.
4. Main file: `app.py`. Leave "App URL" default; optionally enable
   *"Make app public"* (required for a public link).
5. Click **Deploy**. First build takes a few minutes (installs
   requirements.txt).
6. When live, test on the deployed URL:
   - a phishing-looking URL → expect "PHISHING"
   - `https://www.deanhume.com`-style legit URL → expect "LEGITIMATE"
   - empty / malformed input → clean warning, no crash
   - SHAP chart renders
7. Record the deployed URL + date + screenshots in
   `reports/documentation/deployment_report.md` (create during Phase 12).

## Limitations to state publicly

- Prototype for academic demonstration — NOT a production phishing filter.
- URL-text-only analysis; no website visiting, DNS, WHOIS or reputation.
- URL-form sensitivity documented in the app's "About" page.
- Predictions can be wrong; users must not rely on them for credentials.

## Troubleshooting

- **App shows "model not found"**: `rf_phishing.joblib` must be committed —
  check `git ls-files models/`.
- **Build fails on shap/numba**: requirements are pinned; if Streamlit
  Cloud's Python differs, the lock may need regenerating there — check the
  deploy logs first.
- **Cold start slow**: first load compiles/imports shap+sklearn; subsequent
  loads use Streamlit's cache.
