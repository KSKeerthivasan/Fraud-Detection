import os
import sys
import io
import base64
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import create_model
import pandas as pd
import numpy as np
import shap
from sklearn.metrics import (
    auc,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt
import matplotlib

# Set non-interactive backend
matplotlib.use('Agg')

# Append project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(ROOT)

from src import config
from app.utils import load_ml_assets, predict_transaction, get_local_shap_waterfall_fig

app = FastAPI(
    title="Fraud Detection API",
    description="REST API for predicting credit card fraud with SHAP explainability.",
    version="1.1.0"
)

# Enable CORS for local React/Vite frontend development
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load assets on startup
model, scaler, test_samples, training_summary = load_ml_assets()
FIGURES_DIR = Path(config.FIGURES_DIR).resolve()

# Dynamically create Pydantic model for V1-V28, Time, Amount
fields = {
    'Time': (float, ...),
    'Amount': (float, ...)
}
for i in range(1, 29):
    fields[f'V{i}'] = (float, ...)

TransactionInput = create_model('TransactionInput', **fields)


def _compute_heuristic_risk(row: pd.Series) -> float:
    """Fast, deterministic anomaly indicator (0-100) for table preview bars without running SHAP per row."""
    score = 0.0
    v14 = float(row.get("V14", 0.0))
    v17 = float(row.get("V17", 0.0))
    v12 = float(row.get("V12", 0.0))
    v10 = float(row.get("V10", 0.0))
    v4 = float(row.get("V4", 0.0))
    score += max(0.0, -v14) * 9.0
    score += max(0.0, -v17) * 7.0
    score += max(0.0, -v12) * 6.5
    score += max(0.0, -v10) * 4.5
    score += max(0.0, v4) * 4.0
    return round(float(min(99.0, max(1.0, score))), 1)


def _serialize_transaction_summary(idx, row: pd.Series) -> dict:
    time_col = "Hour" if "Hour" in row.index else "Time"
    hour_val = float(row[time_col]) if time_col == "Hour" else round((float(row[time_col]) % 86400) / 3600, 2)
    raw_time = float(row["Time"]) if "Time" in row.index else round(hour_val * 3600, 1)
    return {
        "id": int(idx),
        "hour": round(hour_val, 2),
        "time": raw_time,
        "amount": round(float(row["Amount"]), 2),
        "v1": round(float(row["V1"]), 4),
        "v2": round(float(row["V2"]), 4),
        "v3": round(float(row["V3"]), 4),
        "v4": round(float(row["V4"]), 4),
        "v10": round(float(row.get("V10", 0.0)), 4),
        "v12": round(float(row["V12"]), 4),
        "v14": round(float(row["V14"]), 4),
        "v17": round(float(row["V17"]), 4),
        "actual_class": int(row["Class"]),
        "risk_signal": _compute_heuristic_risk(row),
    }


def _clean_records(records: list) -> list:
    cleaned = []
    for rec in records:
        row = {}
        for k, v in rec.items():
            if isinstance(v, (np.floating, float)):
                row[k] = None if np.isnan(v) else float(v)
            elif isinstance(v, (np.integer, int)):
                row[k] = int(v)
            else:
                row[k] = v
        cleaned.append(row)
    return cleaned


# ─────────────────────────────────────────────────────────────────────────────
# CORE EXISTING ENDPOINTS (Contract 100% preserved)
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/health")
def health_check():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(transaction: TransactionInput):
    try:
        data_dict = transaction.model_dump()
        cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
        df = pd.DataFrame([data_dict], columns=cols)

        result = predict_transaction(model, scaler, df)

        fig = get_local_shap_waterfall_fig(model, result["scaled_df"])
        buf = io.BytesIO()
        fig.savefig(buf, format="png", bbox_inches="tight", facecolor=fig.get_facecolor(), edgecolor='none')
        buf.seek(0)
        img_base64 = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)

        return {
            "prediction_class": int(result["class"]),
            "probability": float(result["probability"]),
            "risk_level": result["risk_level"],
            "risk_color": result["risk_color"],
            "shap_waterfall_base64": img_base64
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# READ-ONLY DASHBOARD ENDPOINTS FOR WEB FRONTEND
# ─────────────────────────────────────────────────────────────────────────────
@app.get("/api/overview")
def get_overview():
    total = int(len(test_samples))
    fraud = int((test_samples["Class"] == 1).sum())
    legit = total - fraud
    metrics = {}
    if training_summary and "best_xgb_metrics" in training_summary:
        metrics = {k: float(v) for k, v in training_summary["best_xgb_metrics"].items()}

    # Top preview: highest anomaly fraud rows + a few legit rows
    fraud_df = test_samples[test_samples["Class"] == 1].sort_values("V14", ascending=True).head(6)
    legit_df = test_samples[test_samples["Class"] == 0].head(4)
    preview_df = pd.concat([fraud_df, legit_df])
    recent_preview = [_serialize_transaction_summary(idx, row) for idx, row in preview_df.iterrows()]

    return {
        "model_loaded": model is not None,
        "dataset": {
            "total": total,
            "fraud": fraud,
            "legit": legit,
            "fraud_rate": round((fraud / total) * 100, 2) if total else 0.0,
            "source_total": 284807,
            "source_fraud_rate": 0.17,
        },
        "metrics": metrics,
        "preview_transactions": recent_preview,
    }


@app.get("/api/transactions")
def list_transactions(
    search: Optional[str] = Query(default="", description="Filter by transaction ID or amount"),
    class_filter: str = Query(default="all", pattern="^(all|fraud|legit)$"),
    min_amount: Optional[float] = Query(default=None),
    max_amount: Optional[float] = Query(default=None),
    sort_by: str = Query(default="id", pattern="^(id|hour|amount|v14|v17|v12|v4|actual_class)$"),
    sort_dir: str = Query(default="asc", pattern="^(asc|desc)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=5, le=100),
):
    df = test_samples.copy()
    df["__id"] = df.index.astype(int)

    counts = {
        "all": int(len(df)),
        "fraud": int((df["Class"] == 1).sum()),
        "legit": int((df["Class"] == 0).sum()),
    }

    if class_filter == "fraud":
        df = df[df["Class"] == 1]
    elif class_filter == "legit":
        df = df[df["Class"] == 0]

    if min_amount is not None:
        df = df[df["Amount"] >= min_amount]
    if max_amount is not None:
        df = df[df["Amount"] <= max_amount]

    q = (search or "").strip().lower()
    if q:
        q_clean = q.replace("#", "").replace("tx", "").replace("$", "").strip()
        id_match = df["__id"].astype(str).str.contains(q_clean, regex=False)
        amt_match = df["Amount"].map(lambda x: f"{x:.2f}").str.contains(q_clean, regex=False)
        df = df[id_match | amt_match]

    col_map = {
        "id": "__id",
        "hour": "Hour" if "Hour" in df.columns else "Time",
        "amount": "Amount",
        "v14": "V14",
        "v17": "V17",
        "v12": "V12",
        "v4": "V4",
        "actual_class": "Class",
    }
    sort_col = col_map[sort_by]
    df = df.sort_values(sort_col, ascending=(sort_dir == "asc"))

    total_filtered = int(len(df))
    total_pages = max(1, (total_filtered + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    page_df = df.iloc[start : start + page_size]

    items = [_serialize_transaction_summary(row["__id"], row) for _, row in page_df.iterrows()]

    return {
        "items": items,
        "page": page,
        "page_size": page_size,
        "total": total_filtered,
        "total_pages": total_pages,
        "counts": counts,
    }


@app.get("/api/transactions/{tx_id}")
def get_transaction_detail(tx_id: int):
    if tx_id not in test_samples.index:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found")

    row = test_samples.loc[tx_id]
    features = {}
    if "Time" in row.index:
        features["Time"] = float(row["Time"])
    elif "Hour" in row.index:
        features["Time"] = round(float(row["Hour"]) * 3600.0, 2)
    else:
        features["Time"] = 0.0

    for i in range(1, 29):
        features[f"V{i}"] = float(row[f"V{i}"])
    features["Amount"] = float(row["Amount"])

    summary = _serialize_transaction_summary(tx_id, row)
    return {
        **summary,
        "features": features,
    }


@app.get("/api/metrics")
def get_metrics():
    if not training_summary:
        return {"best_xgb_metrics": {}, "baselines": [], "thresholds": []}

    baselines = training_summary.get("baselines", [])
    thresholds = training_summary.get("thresholds", [])

    if isinstance(baselines, pd.DataFrame):
        baselines = baselines.to_dict(orient="records")
    if isinstance(thresholds, pd.DataFrame):
        thresholds = thresholds.to_dict(orient="records")

    return {
        "best_xgb_metrics": {k: float(v) for k, v in training_summary.get("best_xgb_metrics", {}).items()},
        "baselines": _clean_records(list(baselines)),
        "thresholds": _clean_records(list(thresholds)),
    }


@app.get("/api/figures/{filename}")
def get_figure(filename: str):
    safe_name = os.path.basename(filename)
    if not safe_name.endswith(".png"):
        raise HTTPException(status_code=400, detail="Only PNG figures are served")
    target = (FIGURES_DIR / safe_name).resolve()
    if FIGURES_DIR not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Figure not found")
    return FileResponse(str(target), media_type="image/png")


# ─────────────────────────────────────────────────────────────────────────────
# NATIVE DARK-TERMINAL CHART DATA ENDPOINTS (Computed once & cached in memory)
# ─────────────────────────────────────────────────────────────────────────────
_CHART_CACHE: dict = {}


def _downsample(arr_x, arr_y, max_points: int = 80):
    n = len(arr_x)
    if n <= max_points:
        idxs = list(range(n))
    else:
        idxs = np.linspace(0, n - 1, max_points, dtype=int).tolist()
        if idxs[-1] != n - 1:
            idxs[-1] = n - 1
    return idxs


def _compute_scaled_test_df() -> pd.DataFrame:
    df = test_samples.drop(columns=["Class"]).copy()
    if "Time" in df.columns and "Hour" not in df.columns:
        df["Hour"] = (df["Time"] % 86400) / 3600
        df = df.drop(columns=["Time"])
    df[["Hour", "Amount"]] = scaler.transform(df[["Hour", "Amount"]])
    # Align column order with XGBoost model expectation if present
    if hasattr(model, "feature_names_in_"):
        df = df[list(model.feature_names_in_)]
    return df


def _recalibrate_probs(prob_smote: np.ndarray, beta: float = 0.00173) -> np.ndarray:
    denom = np.maximum(1e-7, beta * prob_smote + 1.0 - prob_smote)
    return np.clip((beta * prob_smote) / denom, 0.0, 1.0)


@app.get("/api/charts/evaluation")
def get_evaluation_charts():
    if "evaluation" in _CHART_CACHE:
        return _CHART_CACHE["evaluation"]

    X_scaled = _compute_scaled_test_df()
    y_true = test_samples["Class"].astype(int).to_numpy()
    prob_smote = model.predict_proba(X_scaled)[:, 1]
    y_prob = _recalibrate_probs(prob_smote)

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = float(auc(fpr, tpr))
    roc_idxs = _downsample(fpr, tpr, 70)
    roc_points = [
        {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4), "baseline": round(float(fpr[i]), 4)}
        for i in roc_idxs
    ]

    # Precision-Recall Curve
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = float(auc(rec, prec))
    pr_idxs = _downsample(rec, prec, 70)
    pr_points = [
        {"recall": round(float(rec[i]), 4), "precision": round(float(prec[i]), 4)}
        for i in pr_idxs
    ]
    pr_points.sort(key=lambda p: p["recall"])

    # Calibration Curve (10 quantile-safe uniform bins)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    brier = float(brier_score_loss(y_true, y_prob))
    cal_points = [
        {"predicted": round(float(pp), 4), "actual": round(float(pt), 4), "ideal": round(float(pp), 4)}
        for pt, pp in zip(prob_true, prob_pred)
    ]

    # Dense threshold table (0.10 to 0.90) for instant live Confusion Matrix slider
    threshold_grid = []
    for thr in [round(x, 2) for x in np.linspace(0.10, 0.90, 17)]:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        threshold_grid.append({
            "threshold": thr,
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f1), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        })

    payload = {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "sample_size": int(len(y_true)),
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "calibration_curve": cal_points,
        "threshold_grid": threshold_grid,
    }
    _CHART_CACHE["evaluation"] = payload
    return payload


@app.get("/api/charts/explainability")
def get_explainability_charts():
    if "explainability" in _CHART_CACHE:
        return _CHART_CACHE["explainability"]

    X_scaled = _compute_scaled_test_df()
    feature_names = list(X_scaled.columns)

    # 1. XGBoost Feature Importance (Gain)
    booster = model.get_booster()
    raw_gain = booster.get_score(importance_type="gain")
    gain_items = sorted(
        [{"feature": k, "gain": round(float(v), 2)} for k, v in raw_gain.items()],
        key=lambda x: x["gain"],
        reverse=True,
    )[:12]
    max_gain = gain_items[0]["gain"] if gain_items else 1.0
    for item in gain_items:
        item["normalized"] = round((item["gain"] / max_gain) * 100, 1)

    # 2. Global SHAP (stratified sample: all fraud + 250 legit for fast startup)
    fraud_idx = test_samples.index[test_samples["Class"] == 1].tolist()
    legit_idx = test_samples.index[test_samples["Class"] == 0].tolist()[:250]
    sample_idx = fraud_idx + legit_idx
    X_sample = X_scaled.loc[sample_idx]

    explainer = shap.TreeExplainer(model)
    sv = explainer(X_sample)
    vals = sv.values
    base_vals = sv.base_values
    if vals.ndim == 3:
        vals = vals[:, :, 1]
        base_vals = base_vals[:, 1] if np.ndim(base_vals) > 1 else base_vals

    mean_abs = np.mean(np.abs(vals), axis=0)
    mean_signed = np.mean(vals[: len(fraud_idx)], axis=0) if len(fraud_idx) > 0 else np.mean(vals, axis=0)
    order = np.argsort(mean_abs)[::-1][:12]
    max_shap = float(mean_abs[order[0]]) if len(order) else 1.0

    global_shap = []
    for i in order:
        global_shap.append({
            "feature": feature_names[i],
            "mean_abs": round(float(mean_abs[i]), 4),
            "fraud_direction": round(float(mean_signed[i]), 4),
            "normalized": round((float(mean_abs[i]) / max_shap) * 100, 1),
        })

    # 3. Sample Fraud Waterfall (top anomalous fraud transaction by V14)
    top_fraud_id = int(test_samples[test_samples["Class"] == 1].sort_values("V14", ascending=True).index[0])
    pos = sample_idx.index(top_fraud_id)
    row_sv = vals[pos]
    base_val = float(np.atleast_1d(base_vals)[pos] if np.ndim(base_vals) > 0 else base_vals)
    final_val = float(base_val + np.sum(row_sv))
    raw_row = test_samples.loc[top_fraud_id]

    contrib_order = np.argsort(np.abs(row_sv))[::-1][:12]
    sample_contributions = []
    for i in contrib_order:
        fname = feature_names[i]
        raw_val = float(raw_row[fname]) if fname in raw_row.index else float(X_sample.iloc[pos, i])
        sample_contributions.append({
            "feature": fname,
            "raw_value": round(raw_val, 3),
            "shap": round(float(row_sv[i]), 4),
        })

    payload = {
        "gain_importance": gain_items,
        "global_shap": global_shap,
        "sample_fraud": {
            "tx_id": top_fraud_id,
            "amount": round(float(raw_row["Amount"]), 2),
            "base_value": round(base_val, 4),
            "final_value": round(final_val, 4),
            "contributions": sample_contributions,
        },
        "sample_count": int(len(sample_idx)),
    }
    _CHART_CACHE["explainability"] = payload
    return payload
