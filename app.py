"""Phishing URL Detection and Explainability System — Streamlit app (Phase 8).

Pipeline per submission:
    URL text -> validation -> URL-only feature extraction -> Random Forest
    -> prediction + probability -> SHAP explanation -> display.

Safety guarantees:
    * The submitted URL is NEVER visited, fetched, crawled or resolved.
      All features are computed from the URL string only.
    * No external lookups (DNS, WHOIS, reputation APIs) are performed.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend — no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features.url_features import (  # noqa: E402
    FEATURE_COLUMNS, extract_features, extract_features_batch,
    validate_url_input)
from src.explainability.shap_explainer import (  # noqa: E402
    FEATURE_DESCRIPTIONS, explain_url)

MODEL_PATH = ROOT / "models" / "rf_phishing.joblib"
META_PATH = ROOT / "models" / "model_metadata.json"
METRICS_JSON = ROOT / "reports" / "metrics" / "metrics_summary.json"
FIG_DIR = ROOT / "reports" / "figures"

LABEL_MAP = {0: "phishing", 1: "legitimate"}
SAFETY_NOTICE = (
    "This tool analyses the **text** of a URL only. It does not visit the "
    "website or verify its current safety. A legitimate prediction does not "
    "guarantee that a website is safe. **Do not use this result as the sole "
    "basis for entering passwords, payment details or personal information.**"
)


# ---------------------------------------------------------------------------
# Cached resources — loaded once per Streamlit session
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model():
    """Load the trained Random Forest once; show a clean error if absent."""
    if not MODEL_PATH.exists():
        st.error(
            "Trained model not found (`models/rf_phishing.joblib`). "
            "Run `python src/models/train_model.py` first."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata() -> dict:
    if META_PATH.exists():
        return json.loads(META_PATH.read_text(encoding="utf-8"))
    return {}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

MAX_BATCH_URLS = 500  # keep the UI responsive


def page_analyse() -> None:
    st.header("Analyse URLs")
    st.caption(
        "Enter URL(s) below. Only the URL **text** is analysed — the "
        "websites are never visited."
    )

    mode = st.radio("Mode", ["Single URL", "Batch (multiple URLs)"],
                    horizontal=True)

    if mode == "Batch (multiple URLs)":
        batch_section()
        return

    url = st.text_input(
        "URL",
        placeholder="https://example.com/page?x=1",
        help="Paste or type the URL you want assessed.",
    )

    if not st.button("Analyse", type="primary"):
        return

    ok, msg = validate_url_input(url)
    if not ok:
        st.warning(msg)
        return

    model = load_model()
    with st.spinner("Extracting features and predicting…"):
        try:
            feats = extract_features(url)
            X = pd.DataFrame([feats])[FEATURE_COLUMNS].to_numpy()
            proba = model.predict_proba(X)[0]
            classes = list(model.classes_)
            pred = int(model.predict(X)[0])
            pred_idx = classes.index(pred)
            prob_pred = float(proba[pred_idx])
            prob_legit = float(proba[classes.index(1)])
            prob_phish = float(proba[classes.index(0)])

            explanation = explain_url(url, top_k=10)
        except Exception:
            st.error("Something went wrong while analysing this URL. "
                     "Please check the input and try again.")
            return

    # ----- result banner -------------------------------------------------
    if pred == 0:
        st.error(f"### ⚠️ Assessed as: PHISHING  "
                 f"(confidence {prob_pred:.1%})")
    else:
        st.success(f"### ✅ Assessed as: LEGITIMATE  "
                   f"(confidence {prob_pred:.1%})")

    c1, c2, c3 = st.columns(3)
    c1.metric("P(phishing)", f"{prob_phish:.1%}")
    c2.metric("P(legitimate)", f"{prob_legit:.1%}")
    c3.metric("Model", load_metadata().get("model_version", "rf-v1.0"))

    st.caption(
        "Probabilities are model estimates, not guarantees. "
        + explanation["note"]
    )

    # ----- SHAP explanation ----------------------------------------------
    st.subheader("Why this prediction? (SHAP explanation)")
    st.caption(
        "SHAP values show how each URL-text feature pushed the prediction "
        "toward or away from the predicted class. They explain the *model's* "
        "reasoning — they are not proof of safety or maliciousness."
    )

    contrib = explanation["contributions"]
    if contrib:
        fig = render_shap_bar(contrib, explanation["predicted_label"])
        st.pyplot(fig)
        plt.close(fig)

        st.dataframe(
            pd.DataFrame([
                {
                    "Rank": i + 1,
                    "Feature": c["description"],
                    "Feature value": c["feature_value"],
                    "SHAP contribution": c["shap_value"],
                    "Effect": f"{c['direction']} {c['pushes_toward']}",
                }
                for i, c in enumerate(contrib)
            ]),
            hide_index=True,
            use_container_width=True,
        )

        base = explanation["base_rate_expected_value"]
        st.caption(
            f"Base rate (average prediction on training data): "
            f"P(phishing) = {base:.3f}. Positive contributions push toward "
            f"'{explanation['predicted_label']}'; negative ones push away."
        )

    with st.expander("Technical details"):
        st.json({
            "url": url,
            "prediction": explanation["predicted_label"],
            "probabilities": explanation["probabilities"],
            "explanation_seconds": explanation["explanation_seconds"],
        })


def batch_section() -> None:
    """Batch mode: analyse many URLs at once, explain one on demand."""
    col_a, col_b = st.columns(2)
    with col_a:
        pasted = st.text_area(
            "URLs (one per line)",
            placeholder="https://example.com\nhttps://suspect-site.xyz/login",
            height=180,
        )
    with col_b:
        uploaded = st.file_uploader(
            "…or upload a .txt / .csv file",
            type=["txt", "csv"],
        )

    raw_lines: list[str] = []
    if uploaded is not None:
        text = uploaded.getvalue().decode("utf-8", errors="replace")
        if uploaded.name.endswith(".csv"):
            try:
                df_up = pd.read_csv(uploaded)
                url_col = next((c for c in df_up.columns
                                if c.strip().lower() in
                                ("url", "uri", "link", "website")), None)
                if url_col:
                    raw_lines.extend(df_up[url_col].astype(str).tolist())
                else:
                    st.warning("CSV has no 'url' column — using first column.")
                    raw_lines.extend(df_up.iloc[:, 0].astype(str).tolist())
            except Exception:
                raw_lines.extend(text.splitlines())
        else:
            raw_lines.extend(text.splitlines())
    if pasted.strip():
        raw_lines.extend(pasted.splitlines())

    # Normalise: strip, drop empties/comments, dedupe preserving order.
    urls, seen = [], set()
    for line in raw_lines:
        u = line.strip().strip('"').strip("'")
        if not u or u.startswith("#") or u.lower() in seen:
            continue
        seen.add(u.lower())
        urls.append(u)

    if not urls:
        st.info("Paste or upload URLs to begin batch analysis.")
        return
    if len(urls) > MAX_BATCH_URLS:
        st.warning(f"Analysing the first {MAX_BATCH_URLS} of {len(urls)} URLs.")
        urls = urls[:MAX_BATCH_URLS]

    model = load_model()
    with st.spinner(f"Analysing {len(urls)} URLs…"):
        try:
            X = extract_features_batch(urls)[FEATURE_COLUMNS].to_numpy()
            proba = model.predict_proba(X)
            classes = list(model.classes_)
            idx_phish = classes.index(0)
            idx_legit = classes.index(1)
            preds = model.predict(X)
        except Exception:
            st.error("Batch analysis failed. Please check the inputs.")
            return

    results = pd.DataFrame({
        "URL": urls,
        "Assessment": [LABEL_MAP[int(p)] for p in preds],
        "Confidence": [round(float(max(proba[i])), 4) for i in range(len(urls))],
        "P(phishing)": [round(float(proba[i][idx_phish]), 4)
                        for i in range(len(urls))],
        "P(legitimate)": [round(float(proba[i][idx_legit]), 4)
                          for i in range(len(urls))],
    })

    n_phish = int((preds == 0).sum())
    st.metric("Summary", f"{len(urls)} URLs — {n_phish} assessed phishing, "
                        f"{len(urls) - n_phish} legitimate")
    st.dataframe(results, hide_index=True, use_container_width=True,
                 height=min(60 + 35 * len(results), 600))
    st.download_button(
        "Download results CSV",
        results.to_csv(index=False).encode("utf-8"),
        "phishing_batch_results.csv",
        "text/csv",
    )

    st.divider()
    st.subheader("Explain one result")
    choice = st.selectbox("Select a URL to explain", results["URL"].tolist())
    if choice and st.button("Show SHAP explanation"):
        with st.spinner("Computing SHAP explanation…"):
            try:
                explanation = explain_url(choice, top_k=10)
            except Exception:
                st.error("Could not compute explanation for this URL.")
                return
        st.write(f"**Assessment:** {explanation['predicted_label']} "
                 f"(P = {explanation['predicted_class_probability']:.1%})")
        contrib = explanation["contributions"]
        if contrib:
            fig = render_shap_bar(contrib, explanation["predicted_label"])
            st.pyplot(fig)
            plt.close(fig)


def render_shap_bar(contrib: list[dict], predicted_label: str):
    """Horizontal bar chart of top SHAP contributions."""
    items = list(reversed(contrib[:10]))  # largest at top
    names = [c["description"][:38] for c in items]
    values = [c["shap_value"] for c in items]
    colors = ["#d62728" if c["shap_value"] > 0 else "#1f77b4" for c in items]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(names, values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(f"SHAP value (contribution toward '{predicted_label}')")
    ax.set_title(f"Top features pushing toward: {predicted_label}")
    fig.tight_layout()
    return fig


def page_evaluation() -> None:
    st.header("Evaluation summary")
    st.caption("Actual measured results — nothing on this page is estimated.")

    if not METRICS_JSON.exists():
        st.info("Evaluation metrics not found. Run "
                "`python src/evaluation/evaluate.py` first.")
        return

    data = json.loads(METRICS_JSON.read_text(encoding="utf-8"))

    st.subheader("Benchmark test set (PhiUSIIL holdout)")
    bench = data.get("benchmark")
    if bench:
        st.dataframe(pd.DataFrame([{
            "Accuracy": round(bench["accuracy"], 4),
            "Precision (phishing)": round(bench["precision_phishing"], 4),
            "Recall (phishing)": round(bench["recall_phishing"], 4),
            "F1 (phishing)": round(bench["f1_phishing"], 4),
            "FPR": round(bench["fpr_legit_flagged"], 4),
            "ROC-AUC": round(bench["roc_auc"], 4),
        }]), hide_index=True, use_container_width=True)

    recent = data.get("recent")
    if recent:
        st.subheader("Recent dataset (OpenPhish + Tranco)")
        st.dataframe(pd.DataFrame([{
            "Accuracy": round(recent["accuracy"], 4),
            "Recall (phishing)": round(recent["recall_phishing"], 4),
            "FPR": round(recent["fpr_legit_flagged"], 4),
            "ROC-AUC": round(recent["roc_auc"], 4),
        }]), hide_index=True, use_container_width=True)
        st.warning(
            "The recent legitimate set consists of Tranco bare-domain "
            "candidates (`https://domain/`), while 100% of benchmark legit "
            "URLs have the form `https://www.domain` with an empty path. "
            "The near-total flagging of Tranco candidates is a documented "
            "covariate shift (dataset URL-form artifact), not evidence the "
            "model detects all real phishing — see PROJECT_PROGRESS.md."
        )

    timing = data.get("timing")
    if timing:
        st.subheader("Inference timing (per URL)")
        st.dataframe(pd.DataFrame([{
            "Feature extraction (ms)": timing["feature_extraction_ms_mean"],
            "Prediction (ms)": timing["prediction_ms_mean"],
            "SHAP explanation (ms)": timing["shap_explanation_ms_mean"],
            "Total (ms)": timing["total_ms_mean"],
        }]), hide_index=True, use_container_width=True)

    for name, fname in [("Benchmark confusion matrix",
                         "benchmark_confusion_matrix.png"),
                        ("Benchmark ROC curve", "benchmark_roc_curve.png")]:
        p = FIG_DIR / fname
        if p.exists():
            st.subheader(name)
            st.image(str(p), use_container_width=True)


def page_about() -> None:
    st.header("About this system")
    meta = load_metadata()

    st.markdown("**Phishing URL Detection and Explainability System**")
    st.write(
        "An academic CS project: a Random Forest classifier detects phishing "
        "websites from **URL text only**, with SHAP explanations of each "
        "prediction."
    )

    st.subheader("How it works")
    st.markdown(
        "1. You enter a URL as text.\n"
        "2. 32 URL-text features are extracted (lengths, character counts, "
        "structure) — **no network request is ever made**.\n"
        "3. A Random Forest (`rf-v1.0`) predicts phishing vs legitimate.\n"
        "4. SHAP values explain which features drove the prediction."
    )

    st.subheader("Model information")
    rows = {
        "Algorithm": meta.get("algorithm", "RandomForestClassifier"),
        "Version": meta.get("model_version", "rf-v1.0"),
        "Trained": meta.get("trained_at", "unknown"),
        "Features": meta.get("n_features", len(FEATURE_COLUMNS)),
        "Feature scope": "URL text only",
        "Training data": "PhiUSIIL (UCI ID 967), 235,370 cleaned URLs",
        "Label mapping": "0 = phishing, 1 = legitimate",
    }
    st.dataframe(pd.DataFrame(
        [{"Setting": k, "Value": v} for k, v in rows.items()]),
        hide_index=True, use_container_width=True)

    st.subheader("Known limitations")
    st.markdown(
        "- **URL-form sensitivity:** the benchmark legitimate corpus is "
        "uniformly `https://www.domain` with empty path. URLs in other "
        "forms (e.g. bare `https://domain/`) may be misclassified.\n"
        "- **No reputation data:** the model uses URL text only — it cannot "
        "see page content, domain reputation, or hosting history.\n"
        "- **Trained once:** the model is not updated with newly observed "
        "phishing; performance may degrade over time.\n"
        "- **Not a security guarantee:** this is a machine-learning "
        "assessment for demonstration, not a production phishing filter."
    )

    st.subheader("Safety notice")
    st.warning(SAFETY_NOTICE)


# ---------------------------------------------------------------------------
# App entry point
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(
        page_title="Phishing URL Detection & Explainability",
        page_icon="🛡️",
        layout="centered",
    )
    st.title("Phishing URL Detection & Explainability System")
    st.caption("URL-text analysis only — submitted URLs are never visited.")

    page = st.sidebar.radio(
        "Navigate",
        ["Analyse a URL", "Evaluation summary", "About & limitations"],
    )

    # Persistent safety notice on every page
    st.sidebar.warning(SAFETY_NOTICE)

    if page == "Analyse a URL":
        page_analyse()
    elif page == "Evaluation summary":
        page_evaluation()
    else:
        page_about()


if __name__ == "__main__":
    main()
