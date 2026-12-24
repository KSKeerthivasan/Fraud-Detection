"""
app/app.py
Streamlit Dashboard for Explainable Financial Fraud Detection.
Design System: SET-002 — Deep Sapphire Risk Terminal (app/tokens.css)

Tabs:
  1. Predict Transaction   – Test Dataset Explorer + Manual (Advanced) mode
  2. Model Metrics         – Comparative baseline table, threshold table, evaluation curves
  3. Global Explainability – SHAP Summary Plot + XGBoost Feature Importance
"""

import base64
import io
import os
import sys
import pandas as pd
import numpy as np
import requests
import streamlit as st
from PIL import Image

# Allow importing from src package and sibling utils module
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in (ROOT, APP_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from src import config
from utils import (
    load_ml_assets,
    predict_transaction,
    get_local_shap_waterfall_fig,
    get_risk_badge_html,
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection · Risk Terminal",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD LOCKED DESIGN TOKENS (app/tokens.css)
# ─────────────────────────────────────────────────────────────────────────────
TOKENS_CSS_PATH = os.path.join(APP_DIR, "tokens.css")
if os.path.exists(TOKENS_CSS_PATH):
    with open(TOKENS_CSS_PATH, "r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def render_section_header(title: str, caption: str | None = None):
    st.markdown(
        f'<div class="section-header">'
        f'<h2 class="section-header__title"><span class="section-header__bar"></span>{title}</h2>'
        f'</div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(f'<p class="section-caption">{caption}</p>', unsafe_allow_html=True)


def render_param_grid(time_val: float, amount_val: float, v14_val: float, v17_val: float, v12_val: float, v4_val: float, time_sub: str):
    def _tile(label: str, val: str, sub: str | None = None, is_risk: bool | None = None, highlight: bool = False):
        classes = "param-tile"
        if highlight:
            classes += " param-tile--highlight"
        if is_risk is True:
            classes += " param-tile--risk"

        body = f'<span class="param-tile__lbl">{label}</span><span class="param-tile__val">{val}</span>'
        if sub:
            body += f'<span class="param-tile__sub">{sub}</span>'
        if is_risk is not None:
            badge_cls = "pill-badge--fraud" if is_risk else "pill-badge--safe"
            dot_cls = "status-dot--fraud" if is_risk else "status-dot--safe"
            badge_txt = "Risk Factor" if is_risk else "Normal"
            body += (
                f'<span class="pill-badge {badge_cls}">'
                f'<span class="status-dot {dot_cls}"></span>{badge_txt}</span>'
            )
        return f'<div class="{classes}">{body}</div>'

    tiles = "".join(
        [
            _tile("Transaction Time", f"{int(time_val):,}s", time_sub),
            _tile("Transaction Amount", f"${amount_val:,.2f}", "USD currency", highlight=True),
            _tile("V14 · Impact Level", f"{v14_val:.4f}", is_risk=bool(v14_val < -2)),
            _tile("V17 · Anomaly Score", f"{v17_val:.4f}", is_risk=bool(v17_val < -2)),
            _tile("V12 · Variation Ratio", f"{v12_val:.4f}", is_risk=bool(v12_val < -2)),
            _tile("V4 · Sensitivity", f"{v4_val:.4f}", is_risk=bool(v4_val > 2)),
        ]
    )
    st.markdown(f'<div class="param-grid">{tiles}</div>', unsafe_allow_html=True)


def render_chart_header(title: str, subtitle: str):
    st.markdown(
        f'<div class="chart-card-head">'
        f'<p class="chart-card-head__title">{title}</p>'
        f'<p class="chart-card-head__sub">{subtitle}</p>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# LOAD ASSETS
# ─────────────────────────────────────────────────────────────────────────────
model, scaler, test_samples, training_summary = load_ml_assets()
FEATURE_COLS = [c for c in test_samples.columns if c != "Class"]
fraud_count = int((test_samples["Class"] == 1).sum())

# ─────────────────────────────────────────────────────────────────────────────
# COMMAND BAR HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    f"""
    <header class="command-bar">
        <div class="command-bar__left">
            <div class="command-bar__title-row">
                <span class="command-bar__mark" aria-hidden="true">🛡️</span>
                <h1>Explainable Financial Fraud Detection</h1>
            </div>
            <p class="command-bar__subtitle">
                XGBoost + SHAP &middot; Calibrated Bayesian Risk Scoring &middot; Credit Card Transaction Auditing
            </p>
        </div>
        <div class="command-bar__right">
            <span class="status-chip status-chip--live">
                <span class="status-dot status-dot--safe"></span>Model Calibrated
            </span>
            <span class="status-chip">Test Set: {len(test_samples):,} tx</span>
            <span class="status-chip">
                <span class="status-dot status-dot--fraud"></span>{fraud_count:,} Flagged
            </span>
        </div>
    </header>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────────────────────
# TOP-LEVEL KPI STRIP
# ─────────────────────────────────────────────────────────────────────────────
if training_summary:
    m = training_summary["best_xgb_metrics"]
    kpis = [
        ("Precision",   f"{m['Precision']:.4f}",   "@ threshold 0.50",     "kpi-card--accent"),
        ("Recall",      f"{m['Recall']:.4f}",       "Fraud Detection Rate", "kpi-card--safe"),
        ("F1 Score",    f"{m['F1 Score']:.4f}",     "Harmonic Mean",        "kpi-card--teal"),
        ("ROC-AUC",     f"{m['ROC-AUC']:.4f}",      "Ranking Quality",      "kpi-card--accent"),
        ("PR-AUC",      f"{m['PR-AUC']:.4f}",       "Imbalanced Perf.",     "kpi-card--warn"),
        ("Brier Score", f"{m['Brier Score']:.4f}",  "Calibration Quality",  "kpi-card--safe"),
    ]
    kpi_cols = st.columns(6)
    for col, (lbl, val, sub, tone) in zip(kpi_cols, kpis):
        col.markdown(
            f'<div class="kpi-card {tone}">'
            f'<div class="kpi-card__header"><span class="kpi-card__label">{lbl}</span></div>'
            f'<div class="kpi-card__value">{val}</div>'
            f'<div class="kpi-card__footer"><span class="kpi-card__sub">{sub}</span></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────────────────────
# NAVIGATION TABS (Underline Style)
# ─────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(
    ["Predict Transaction", "Model Metrics", "Global Explainability"]
)

# ══════════════════════════════════════════════════════════════════
# TAB 1 – PREDICT TRANSACTION
# ══════════════════════════════════════════════════════════════════
with tab1:
    render_section_header(
        "Transaction Prediction",
        "Inspect a transaction from the held-out test split or enter raw PCA features manually for real-time scoring.",
    )

    mode = st.radio(
        "Input mode",
        ["Test Dataset Explorer (Recommended)", "Advanced – Manual Feature Entry"],
        horizontal=True,
    )

    # ── MODE A: Test Dataset Explorer ─────────────────────────────
    if "Test Dataset" in mode:
        filter_col, idx_col = st.columns([1, 2])
        with filter_col:
            show_filter = st.selectbox(
                "Filter by class",
                ["All Transactions", "Fraudulent Only", "Legitimate Only"],
            )

        if show_filter == "Fraudulent Only":
            display_df = test_samples[test_samples["Class"] == 1]
        elif show_filter == "Legitimate Only":
            display_df = test_samples[test_samples["Class"] == 0]
        else:
            display_df = test_samples

        with idx_col:
            selected_idx = st.selectbox(
                f"Select transaction ({len(display_df):,} matching records)",
                options=display_df.index.tolist(),
                format_func=lambda i: (
                    f"TX #{i}  ·  {'FRAUD' if test_samples.loc[i, 'Class'] == 1 else 'LEGIT'}"
                    f"  ·  ${test_samples.loc[i, 'Amount']:,.2f}"
                ),
            )

        # Styled data table — hairline borders + crimson left stripe for fraud rows
        time_col = "Hour" if "Hour" in test_samples.columns else "Time"
        preview_cols = [time_col, "Amount", "V1", "V2", "V3", "V4", "V14", "V17", "Class"]

        def _highlight_fraud(row):
            if row["Class"] == 1:
                return [
                    "background-color: rgba(198, 44, 96, 0.14); color: #FECDD3; border-left: 3px solid #E11D48"
                    if idx == 0
                    else "background-color: rgba(198, 44, 96, 0.14); color: #FECDD3"
                    for idx in range(len(row))
                ]
            return [""] * len(row)

        st.dataframe(
            display_df[preview_cols]
            .style.apply(_highlight_fraud, axis=1)
            .format(
                {
                    "Amount": "${:,.2f}",
                    time_col: "{:.2f}",
                    "V1": "{:.3f}",
                    "V2": "{:.3f}",
                    "V3": "{:.3f}",
                    "V4": "{:.3f}",
                    "V14": "{:.3f}",
                    "V17": "{:.3f}",
                }
            ),
            use_container_width=True,
            height=290,
        )

        raw_row = test_samples.loc[[selected_idx]].copy()
        raw_row.drop(columns=["Class"], inplace=True)
        actual_label = int(test_samples.loc[selected_idx, "Class"])

        render_section_header("Selected Transaction Parameters")
        t_val = (
            test_samples.loc[selected_idx, "Hour"] * 3600
            if "Hour" in test_samples.columns
            else test_samples.loc[selected_idx, "Time"]
        )
        render_param_grid(
            time_val=t_val,
            amount_val=test_samples.loc[selected_idx, "Amount"],
            v14_val=test_samples.loc[selected_idx, "V14"],
            v17_val=test_samples.loc[selected_idx, "V17"],
            v12_val=test_samples.loc[selected_idx, "V12"],
            v4_val=test_samples.loc[selected_idx, "V4"],
            time_sub="Relative timestamp",
        )

    # ── MODE B: Manual Entry ───────────────────────────────────────
    else:
        with st.expander("Feature Input Panel (Raw Unscaled Values)", expanded=True):
            c1, c2, _ = st.columns([1, 1, 2])
            time_val = c1.number_input("Time (seconds)", value=50000.0, step=1000.0)
            amount_val = c2.number_input("Amount (USD)", value=50.0, step=0.01)

            st.markdown(
                '<p class="section-caption" style="margin-top:0.65rem;">'
                'PCA Features V1 – V28 &mdash; anonymous components standardised by card issuer.</p>',
                unsafe_allow_html=True,
            )
            v_vals = {}
            vcols = st.columns(7)
            for i in range(1, 29):
                v_vals[f"V{i}"] = vcols[(i - 1) % 7].number_input(
                    f"V{i}", value=0.0, step=0.01, key=f"v{i}"
                )

        raw_row = pd.DataFrame(
            [{"Time": time_val, **v_vals, "Amount": amount_val}], columns=FEATURE_COLS
        )
        actual_label = None

        render_section_header("Configured Transaction Parameters")
        render_param_grid(
            time_val=time_val,
            amount_val=amount_val,
            v14_val=v_vals["V14"],
            v17_val=v_vals["V17"],
            v12_val=v_vals["V12"],
            v4_val=v_vals["V4"],
            time_sub="Manual input",
        )

    # ── RUN PREDICTION ────────────────────────────────────────────
    predict_btn = st.button("Run Fraud Detection", type="primary", use_container_width=True)

    if predict_btn:
        with st.spinner("Scoring transaction via FastAPI backend..."):
            try:
                payload = raw_row.iloc[0].to_dict()
                if "Hour" in payload and "Time" not in payload:
                    payload["Time"] = payload.pop("Hour") * 3600
                api_url = os.getenv("API_URL", "http://localhost:8000")
                response = requests.post(f"{api_url}/predict", json=payload)
                response.raise_for_status()
                result = response.json()
            except Exception as e:
                st.error(
                    f"API Error: Please ensure the FastAPI backend is running on port 8000.\n\nDetails: {e}"
                )
                st.stop()

        render_section_header("Inference Result & Risk Assessment")
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            if result["prediction_class"] == 1:
                st.markdown(
                    '<div class="verdict-banner verdict-banner--fraud">'
                    '<span class="verdict-banner__kicker">Decision &middot; Flagged</span>'
                    '<p class="verdict-banner__title">Fraudulent Transaction Detected</p>'
                    '<p class="verdict-banner__desc">Anomalous PCA signals exceed the calibrated risk threshold.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="verdict-banner verdict-banner--legit">'
                    '<span class="verdict-banner__kicker">Decision &middot; Cleared</span>'
                    '<p class="verdict-banner__title">Legitimate Transaction</p>'
                    '<p class="verdict-banner__desc">Transaction parameters fall within expected cardholder patterns.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )

        with col_b:
            st.markdown(
                f'<div class="risk-panel">{get_risk_badge_html(result["risk_level"], result["probability"])}</div>',
                unsafe_allow_html=True,
            )
            st.progress(
                result["probability"],
                text=f"Calibrated Fraud Probability: {result['probability']*100:.2f}%",
            )

        if actual_label is not None:
            correct = result["prediction_class"] == actual_label
            st.info(
                f"**Ground Truth:** {'Fraud' if actual_label == 1 else 'Legitimate'}  |  "
                f"**Model Prediction:** {'Correct' if correct else 'Incorrect'}"
            )

        # ── EXPLAIN PREDICTION ────────────────────────────────────
        render_section_header(
            "SHAP Local Explanation",
            "Features pushing the prediction toward fraud appear in red (positive SHAP); features pushing toward legitimate appear in blue (negative SHAP).",
        )
        with st.spinner("Rendering SHAP waterfall explanation..."):
            img_data = base64.b64decode(result["shap_waterfall_base64"])
            image = Image.open(io.BytesIO(img_data))
            st.image(image, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# TAB 2 – MODEL METRICS
# ══════════════════════════════════════════════════════════════════
with tab2:
    render_section_header(
        "Baseline Model Comparison",
        "All models evaluated post-recalibration on the identical held-out stratified test split. Best values highlighted.",
    )
    if training_summary and "baselines" in training_summary:
        baseline_df = pd.DataFrame(training_summary["baselines"])
        st.dataframe(
            baseline_df.style.highlight_max(
                subset=["Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"],
                color="rgba(37, 99, 235, 0.25)",
            )
            .highlight_min(
                subset=["Brier Score"],
                color="rgba(34, 197, 94, 0.22)",
            )
            .format(
                {c: "{:.4f}" for c in ["Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC", "Brier Score"]}
            ),
            use_container_width=True,
        )

    render_section_header(
        "Threshold Sensitivity Analysis",
        "Lowering the decision threshold increases recall (catches more fraud) at the cost of precision (more false alarms).",
    )
    if training_summary and "thresholds" in training_summary:
        thresh_df = pd.DataFrame(training_summary["thresholds"])
        st.dataframe(
            thresh_df.style.format(
                {c: "{:.4f}" for c in ["Precision", "Recall", "F1 Score"]}
            ),
            use_container_width=True,
        )

    render_section_header(
        "Evaluation Curves",
        "Diagnostic curves validating ranking performance, precision-recall trade-off, and probability calibration.",
    )
    curve_specs = [
        ("Confusion Matrix", "Classification breakdown @ 0.50 threshold", "confusion_matrix.png"),
        ("ROC Curve", "True positive vs false positive rate across thresholds", "roc_curve.png"),
        ("Precision-Recall Curve", "Primary imbalance-aware evaluation metric", "precision_recall_curve.png"),
        ("Calibration Curve", "Predicted vs observed fraud probability post-Bayes", "calibration_curve.png"),
    ]

    img_cols = st.columns(2)
    for idx, (title, sub, fname) in enumerate(curve_specs):
        path = os.path.join(config.FIGURES_DIR, fname)
        if os.path.exists(path):
            with img_cols[idx % 2]:
                render_chart_header(title, sub)
                st.image(path, use_container_width=True)

# ══════════════════════════════════════════════════════════════════
# TAB 3 – GLOBAL EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════
with tab3:
    render_section_header(
        "SHAP Global Summary Plot",
        "Each dot is one transaction. Horizontal position shows SHAP impact; color encodes feature value (red = high, blue = low).",
    )
    shap_summary_path = os.path.join(config.FIGURES_DIR, "shap_summary.png")
    if os.path.exists(shap_summary_path):
        render_chart_header("Beeswarm Attribution", "Top features ranked by mean absolute SHAP value")
        st.image(shap_summary_path, use_container_width=True)

    col_fi, col_force = st.columns(2)
    with col_fi:
        render_section_header("XGBoost Feature Importance")
        fi_path = os.path.join(config.FIGURES_DIR, "xgboost_feature_importance.png")
        if os.path.exists(fi_path):
            render_chart_header("Gain Importance", "Average gain contributed by each split feature")
            st.image(fi_path, use_container_width=True)

    with col_force:
        render_section_header("SHAP Waterfall – Sample Fraud")
        wf_path = os.path.join(config.FIGURES_DIR, "shap_waterfall.png")
        if os.path.exists(wf_path):
            render_chart_header("Sample Case Breakdown", "Cumulative push from base rate to fraud score")
            st.image(wf_path, use_container_width=True)

    render_section_header("SHAP Force Plot – Sample Fraud")
    force_path = os.path.join(config.FIGURES_DIR, "shap_force.png")
    if os.path.exists(force_path):
        render_chart_header("Additive Force View", "Individual feature forces balancing fraud probability")
        st.image(force_path, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <footer class="app-footer">
        <span>Explainable Financial Fraud Detection &middot; <code>XGBoost</code> <code>SHAP</code> <code>FastAPI</code> <code>Streamlit</code></span>
        <span>Dataset: Kaggle Credit Card Fraud Detection &middot; 284,807 tx (0.17% fraud)</span>
    </footer>
    """,
    unsafe_allow_html=True,
)
