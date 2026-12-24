# Sentinel

> Real-time credit card fraud detection backed by calibrated XGBoost, TreeSHAP explanations, a FastAPI inference service, and a dark-obsidian React risk terminal.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.2-EC6C00?style=flat-square&logo=xgboost)](https://xgboost.ai)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React 18](https://img.shields.io/badge/React-18-61DAFB?style=flat-square&logo=react&logoColor=black)](https://react.dev)
[![Vite 6](https://img.shields.io/badge/Vite-6-646CFF?style=flat-square&logo=vite&logoColor=white)](https://vite.dev)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind-3.4-06B6D4?style=flat-square&logo=tailwindcss&logoColor=white)](https://tailwindcss.com)
[![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-EF4444?style=flat-square)](https://shap.readthedocs.io)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![CI](https://img.shields.io/badge/CI-GitHub_Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

---

[Why Sentinel](#why-sentinel) · [Architecture](#architecture) · [Quickstart](#quickstart) · [API Reference](#api-reference) · [Model Performance](#model-performance) · [Visual Gallery](#visual-gallery) · [Design Decisions](#engineering-design-decisions) · [Contributing](#contributing)

---

## Why Sentinel

Credit card fraud makes up **0.17%** of the dataset (492 out of 284,807 transactions). A dummy model that rubber-stamps every transaction as legitimate hits **99.83% accuracy** and catches nothing.

Most portfolio fraud repos stop at a Jupyter notebook with leaked SMOTE and an unexplained probability. Sentinel fixes the actual production problems:

- **Zero leakage during tuning.** SMOTE sits strictly inside `imblearn.Pipeline` within 5-fold `StratifiedKFold`, so synthetic fraud rows never bleed into validation folds.
- **Probabilities that mean something.** Oversampling balances training to ~50/50, which wildly inflates raw `predict_proba` outputs. A Bayesian prior correction (`β = 0.00173`) pulls them back to real-world odds.
- **Per-transaction audit trails.** Every prediction runs `shap.TreeExplainer` on the fly and returns the exact feature push behind the decision.
- **A real web frontend, not just a notebook UI.** The new **React + Vite + Tailwind** risk terminal (`web/`) sits on top of the decoupled FastAPI backend with a collapsible left rail, clickable HTML table, slide-over right inspector drawer, `Cmd+K` palette, and live dark-mode charts. *(The original Streamlit app stays intact in `app/app.py` as a fallback.)*

---

## Architecture

### System Topology

![Sentinel System Topology](docs/assets/system-topology.svg)

<sub>Source diagram: [`docs/diagrams/system-topology.d2`](docs/diagrams/system-topology.d2)</sub>

### ML Training & Recalibration Pipeline

![ML Training & Bayesian Recalibration Pipeline](docs/assets/ml-pipeline.svg)

<sub>Source diagram: [`docs/diagrams/ml-pipeline.d2`](docs/diagrams/ml-pipeline.d2)</sub>

### Real-Time Scoring & SHAP Sequence

![Real-Time Scoring & SHAP Sequence](docs/assets/scoring-sequence.svg)

<sub>Source diagram: [`docs/diagrams/scoring-sequence.d2`](docs/diagrams/scoring-sequence.d2)</sub>

---

## Quickstart

Pre-trained model artifacts (`models/`) and the held-out test sample (`data/test_samples.csv`) are already in the repo. You can run the full stack in two terminals without retraining.

### Prerequisites

- **Python 3.12+**
- **Node.js 20+** and **npm**
- *(Optional)* **Docker Desktop** for containerised deployment

### 1. Start the FastAPI Backend

```bash
git clone https://github.com/KSKeerthivasan/Fraud-Detection.git
cd Fraud-Detection

python -m venv venv
venv\Scripts\activate          # Windows PowerShell
# source venv/bin/activate     # Linux / macOS

pip install -r requirements.txt
uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Quick check:

```bash
curl http://127.0.0.1:8000/health
# Expected: {"status":"ok","model_loaded":true}
```

### 2. Start the Sentinel Web Terminal

Open a second terminal:

```bash
cd web
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

Open **http://127.0.0.1:5173**. Vite proxies `/api`, `/predict`, and `/health` to FastAPI on port `8000`.

### Optional Workflows

```bash
# Retrain the full ML pipeline (place Kaggle creditcard.csv in data/ first)
python src/eda.py
python src/train.py

# Run the legacy Streamlit backup dashboard (port 8501)
streamlit run app/app.py

# Launch FastAPI + Streamlit via Docker Compose
docker-compose up --build
```

---

## API Reference

Swagger UI lives at **http://127.0.0.1:8000/docs**.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service status and whether the XGBoost model loaded |
| `POST` | `/predict` | Validates 30 features (`Time`, `V1`–`V28`, `Amount`), returns calibrated fraud score + base64 SHAP waterfall |
| `GET` | `/api/overview` | Dataset counts, best XGBoost KPIs, and top priority triage preview |
| `GET` | `/api/transactions` | Paginated, searchable, filterable, sortable query over `test_samples.csv` |
| `GET` | `/api/transactions/{tx_id}` | Full 30 raw features for a single transaction |
| `GET` | `/api/metrics` | Baseline comparison table and threshold sensitivity rows |
| `GET` | `/api/charts/evaluation` | Cached ROC, PR, calibration curves, and 17-point threshold confusion-matrix grid |
| `GET` | `/api/charts/explainability` | Cached XGBoost gain (top 12), mean `|SHAP|` (top 12), and top fraud case diverging contributions |
| `GET` | `/api/figures/{filename}` | Serves archived PNG figures from `reports/figures/` (safe basename check) |

<details>
<summary><strong>Example <code>POST /predict</code> request &amp; response</strong></summary>

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Time": 11629, "Amount": 1.00,
    "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 8.61, "V5": 0, "V6": 0, "V7": 0,
    "V8": 0, "V9": 0, "V10": -2.77, "V11": 0, "V12": -17.63, "V13": 0, "V14": -18.82,
    "V15": 0, "V16": 0, "V17": -15.23, "V18": 0, "V19": 0, "V20": 0, "V21": 0,
    "V22": 0, "V23": 0, "V24": 0, "V25": 0, "V26": 0, "V27": 0, "V28": 0
  }'
```

```json
{
  "prediction_class": 1,
  "probability": 0.9933,
  "risk_level": "High",
  "risk_color": "red",
  "shap_waterfall_base64": "<base64-encoded dark PNG>"
}
```
</details>

---

## Model Performance

All models were trained with leak-proof SMOTE and evaluated post-recalibration on the identical held-out stratified split.

| Model | Precision | Recall | F1 Score | ROC-AUC | PR-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.056 | 0.918 | 0.105 | 0.971 | 0.724 | 0.0249 |
| Random Forest | 0.849 | 0.806 | 0.827 | 0.974 | 0.855 | 0.0006 |
| XGBoost (Default) | 0.705 | 0.878 | 0.782 | 0.977 | 0.876 | 0.0007 |
| **XGBoost (Tuned)** | **0.962** | **0.766** | **0.852** | **0.982** | **0.870** | **0.0004** |

### Threshold Trade-Off (Tuned XGBoost)

| Threshold | Precision | Recall | F1 Score | When to use |
| :---: | :---: | :---: | :---: | :--- |
| `0.30` | 0.962 | 0.776 | 0.859 | Higher fraud capture tolerance |
| **`0.50`** | **0.962** | **0.765** | **0.852** | **Default balanced operating point** |
| `0.70` | 0.959 | 0.724 | 0.826 | Minimize customer friction / false alarms |

---

## Visual Gallery

All screenshots below are framed locally inside obsidian browser chrome using [`docs/scripts/frame_screenshots.py`](docs/scripts/frame_screenshots.py).

### Sentinel Risk Terminal — Live App

**Overview — KPI Strip, Benchmark Chart & Priority Triage Queue**
![Sentinel Overview](docs/assets/sentinel-overview-framed.png)

**Slide-Over Right Inspector — Live `POST /predict` (`TX #8615`, `99.33%`) & Dark SHAP Waterfall**
![Sentinel Inspector Drawer](docs/assets/sentinel-drawer-framed.png)

| Model Metrics (Live Heatmap & ROC) | Global Explainability (SHAP & Gain) |
| :---: | :---: |
| ![Sentinel Model Metrics](docs/assets/sentinel-metrics-framed.png) | ![Sentinel Explainability](docs/assets/sentinel-explainability-framed.png) |

**Diverging SHAP Attribution — Sample Fraud (`TX #8615`)**
![Sentinel Diverging SHAP](docs/assets/sentinel-diverging-shap-framed.png)

<details>
<summary><strong>Archived Pipeline Figures (Static Matplotlib Outputs)</strong></summary>

| Confusion Matrix | ROC Curve |
| :---: | :---: |
| ![Confusion Matrix](reports/figures/confusion_matrix.png) | ![ROC Curve](reports/figures/roc_curve.png) |

| Precision–Recall Curve | Probability Calibration Curve |
| :---: | :---: |
| ![Precision-Recall Curve](reports/figures/precision_recall_curve.png) | ![Calibration Curve](reports/figures/calibration_curve.png) |

| SHAP Global Summary (Beeswarm) | XGBoost Feature Importance (Gain) |
| :---: | :---: |
| ![SHAP Summary](reports/figures/shap_summary.png) | ![XGBoost Feature Importance](reports/figures/xgboost_feature_importance.png) |

</details>

---

## Engineering Design Decisions

<details>
<summary><strong>Why Bayesian recalibration after SMOTE?</strong></summary>

SMOTE forces the minority class up to match the majority during training. That helps tree splits, but it breaks the output probability scale. Bayes' rule corrects the prior shift directly:

```text
P(fraud | x) = (β · P_smote) / (β · P_smote + 1 − P_smote)
```

With `β = 0.00173` (true fraud prevalence), the score drops from an inflated SMOTE prior back to a calibrated real-world probability. Brier Score lands at `0.0004`.
</details>

<details>
<summary><strong>Why move the frontend from Streamlit to React + Vite?</strong></summary>

Streamlit is great for getting a model on screen in 30 minutes. It falls apart the moment you want custom table rows, inline risk bars, a slide-over inspector drawer, keyboard stepping (`J`/`K`/`Esc`), or native dark-mode charts that don't clash with a terminal layout. Because inference already lived behind FastAPI, swapping in `web/` kept the entire ML and API layer untouched.
</details>

<details>
<summary><strong>Why instantiate <code>TreeExplainer</code> dynamically instead of pickling it?</strong></summary>

Pickled SHAP explainers bloat artifact size and break across library upgrades. `shap.TreeExplainer(model)` only reads the tree structure in memory, so creating it on demand inside `/predict` avoids version-mismatch crashes.
</details>

<details>
<summary><strong>What are the current limitations?</strong></summary>

- **Static dataset:** Trained on European cardholder transactions from September 2013 (`creditcard.csv`). PCA components `V1`–`V28` are anonymized by the issuer, so domain-specific feature names aren't available.
- **No online drift monitor yet:** Retraining is manual (`python src/train.py`).
- **Single-process inference:** Fine for local demos and moderate traffic; production throughput would move artifacts to object storage and run behind multiple workers or a queue.
</details>

---

## Project Structure

```text
Fraud-Detection/
├── api/
│   └── main.py                 # FastAPI backend (/health, /predict, /api/*)
├── web/                        # Sentinel React 18 + Vite 6 + Tailwind terminal
│   ├── public/favicon.svg
│   ├── src/
│   │   ├── components/         # Sidebar, Topbar, CommandPalette, InspectorDrawer, TransactionTable
│   │   ├── pages/              # Overview, Transactions, RiskLab, Metrics, Explainability
│   │   ├── api.ts              # Typed HTTP client
│   │   └── types.ts            # Shared TypeScript interfaces
│   └── vite.config.ts          # Dev proxy to FastAPI :8000
├── app/                        # Legacy Streamlit dashboard (backup)
│   ├── app.py
│   ├── tokens.css
│   └── utils.py                # Shared asset loading, scaling, prediction & SHAP helpers
├── src/                        # ML pipeline (config, eda, preprocess, train, evaluate, explain)
├── models/                     # Trained XGBoost model, RobustScaler, training_summary
├── data/                       # test_samples.csv (download creditcard.csv here to retrain)
├── reports/
│   ├── figures/                # Pipeline evaluation & SHAP PNGs
│   └── executive_summary.md
├── output/                     # Legacy dashboard screenshots
├── tests/test_api.py           # FastAPI pytest suite
├── design-system.md            # UI/UX token & layout spec
├── docs/
│   ├── DESIGN_AND_TOOLS.md     # Pinterest refs, agent skills & tools used
│   ├── diagrams/               # Editable D2 diagram source files
│   ├── assets/                 # Dark-obsidian SVGs & framed screenshots
│   └── scripts/                # Local Pillow screenshot framer
├── .github/workflows/ci.yml    # GitHub Actions: pytest → Docker image builds
├── Dockerfile.api
├── Dockerfile.frontend
├── docker-compose.yml
└── requirements.txt
```

---

## Testing & CI/CD

Every push to `main` or `master` runs [`.github/workflows/ci.yml`](.github/workflows/ci.yml): install Python 3.12 deps → run `pytest` → build API and frontend Docker images.

Run the checks locally:

```bash
# Backend contract tests
pytest -q

# Frontend type-check & production build
cd web && npm run build
```

---

## Roadmap

- [ ] Re-generate the archived matplotlib PNGs in `reports/figures/` on a dark `#09090B` theme
- [ ] Add `Dockerfile` for the React/Vite `web/` terminal (Nginx static serve + API proxy)
- [ ] Add data drift monitoring (Evidently AI) and scheduled retraining hooks
- [ ] Move `.joblib` artifacts to S3-compatible object storage for cloud deployment

---

## Contributing

1. Fork the repo and branch from `main` (`git checkout -b feat/short-name`).
2. Keep existing `/health` and `/predict` contracts backwards compatible.
3. Verify both `pytest -q` and `cd web && npm run build` pass before opening a PR.

---

## License

MIT License — see [`LICENSE`](LICENSE) for details.

---

Built by **Keerthivasan K S** · XGBoost · TreeSHAP · FastAPI · React · Vite · Tailwind · Docker
