"""
app/utils.py
Helper utilities for the Streamlit dashboard.
Handles model loading, feature scaling, prediction, and SHAP explanation generation.
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import shap
import streamlit as st

# Allow importing from the src package
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config


@st.cache_resource
def load_ml_assets():
    """
    Loads and caches the trained XGBoost model, RobustScaler, test samples CSV,
    and optional training summary metadata.
    Uses st.cache_resource so heavy objects are loaded only once per session.
    """
    model = joblib.load(config.XGB_MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    test_samples = pd.read_csv(config.TEST_DATA_PATH, index_col=0)

    summary_path = os.path.join(config.MODELS_DIR, "training_summary.joblib")
    training_summary = joblib.load(summary_path) if os.path.exists(summary_path) else None

    return model, scaler, test_samples, training_summary


def scale_features(raw_features_df: pd.DataFrame, scaler) -> pd.DataFrame:
    """
    Transforms Time into Hour, and scales Hour and Amount using the fitted RobustScaler.
    V1-V28 are already PCA-transformed and do not require further scaling.
    """
    scaled = raw_features_df.copy()
    if "Time" in scaled.columns:
        scaled["Hour"] = (scaled["Time"] % 86400) / 3600
        scaled = scaled.drop(columns=["Time"])

    # Ensure column order matches scaler training
    cols = ["Hour", "Amount"]
    scaled[cols] = scaler.transform(scaled[cols])
    return scaled


def predict_transaction(model, scaler, raw_features_df: pd.DataFrame) -> dict:
    """
    Accepts a single-row raw feature DataFrame, scales it, and returns:
      - class (0 or 1)
      - probability (float)
      - risk_level ('Low' | 'Medium' | 'High')
      - risk_color  ('green' | 'orange' | 'red')
      - scaled_df   (the scaled DataFrame for downstream SHAP use)
    """
    scaled_df = scale_features(raw_features_df, scaler)
    prob_smote = float(model.predict_proba(scaled_df)[0, 1])

    # Recalibrate probability due to SMOTE training oversampling
    # Training set fraud ratio is ~0.17%
    beta = 0.00173
    prob = (beta * prob_smote) / max(1e-7, (beta * prob_smote + 1 - prob_smote))
    prob = min(max(prob, 0.0), 1.0)

    if prob < 0.30:
        risk_level, risk_color = "Low", "green"
    elif prob < 0.70:
        risk_level, risk_color = "Medium", "orange"
    else:
        risk_level, risk_color = "High", "red"

    return {
        "class": int(prob >= 0.50),
        "probability": prob,
        "risk_level": risk_level,
        "risk_color": risk_color,
        "scaled_df": scaled_df,
    }


def get_local_shap_waterfall_fig(model, scaled_features_df: pd.DataFrame):
    """
    Dynamically creates a SHAP TreeExplainer and returns a matplotlib figure
    showing the waterfall plot for the first row of scaled_features_df.
    """
    plt.style.use("dark_background")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(scaled_features_df)

    # For binary XGBoost classifiers shap_values may be 3-D: (n, features, 2)
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    # Match Pin 1 Clinical Obsidian card surface (#111113)
    fig, ax = plt.subplots(figsize=(10, 6.2), facecolor="#111113")
    ax.set_facecolor("#111113")

    try:
        shap.plots.waterfall(shap_values[0], max_display=12, show=False)
    except IndexError:
        pass

    ax = fig.gca()
    ax.set_facecolor("#111113")
    current_title = ax.get_title()
    ax.set_title(current_title, color="#FAFAFA", fontweight="bold", fontsize=12, pad=14)

    ax.tick_params(colors="#8B8B94", labelsize=9.5)
    ax.xaxis.label.set_color("#A1A1AA")
    ax.yaxis.label.set_color("#A1A1AA")

    for spine in ax.spines.values():
        spine.set_edgecolor("#232326")

    for txt in ax.texts:
        txt.set_color("#FAFAFA")
        txt.set_fontsize(9)

    plt.tight_layout()
    return fig


def get_risk_badge_html(risk_level: str, probability: float) -> str:
    """
    Returns styled HTML for a SET-002 full-pill risk badge with a leading 6px status dot.
    Matches Pinterest discovery refs (pins 444660163238856065, 350577152266452519).
    """
    color_map = {
        "Low": {
            "bg": "rgba(34, 197, 94, 0.12)",
            "border": "rgba(34, 197, 94, 0.32)",
            "text": "#4ADE80",
            "dot": "#22C55E",
        },
        "Medium": {
            "bg": "rgba(250, 134, 23, 0.12)",
            "border": "rgba(250, 134, 23, 0.35)",
            "text": "#FDBA74",
            "dot": "#FA8617",
        },
        "High": {
            "bg": "rgba(198, 44, 96, 0.14)",
            "border": "rgba(225, 29, 72, 0.40)",
            "text": "#FDA4AF",
            "dot": "#E11D48",
        },
    }
    style = color_map.get(
        risk_level,
        {
            "bg": "rgba(147, 162, 183, 0.12)",
            "border": "rgba(147, 162, 183, 0.30)",
            "text": "#CBD5E1",
            "dot": "#93A2B7",
        },
    )
    return (
        f'<div style="display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap;margin-bottom:10px;">'
        f'<span style="display:inline-flex;align-items:center;gap:8px;padding:6px 14px;'
        f'border-radius:9999px;background:{style["bg"]};border:1px solid {style["border"]};'
        f'color:{style["text"]};font-family:\'IBM Plex Sans\',sans-serif;font-size:0.76rem;'
        f'font-weight:600;letter-spacing:0.05em;text-transform:uppercase;">'
        f'<span style="width:7px;height:7px;border-radius:50%;background:{style["dot"]};display:inline-block;"></span>'
        f'{risk_level} Risk</span>'
        f'<span style="font-family:\'IBM Plex Mono\',monospace;font-variant-numeric:tabular-nums;'
        f'font-size:1.35rem;font-weight:600;color:#F4F5F7;">{probability*100:.2f}%</span>'
        f'</div>'
    )
