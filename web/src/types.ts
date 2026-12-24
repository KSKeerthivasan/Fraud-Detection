export type RouteId = 'overview' | 'transactions' | 'lab' | 'metrics' | 'explainability';

export interface TransactionSummary {
  id: number;
  hour: number;
  time: number;
  amount: number;
  v1: number;
  v2: number;
  v3: number;
  v4: number;
  v10: number;
  v12: number;
  v14: number;
  v17: number;
  actual_class: number;
  risk_signal: number;
}

export interface TransactionDetail extends TransactionSummary {
  features: Record<string, number>;
}

export interface TransactionsResponse {
  items: TransactionSummary[];
  page: number;
  page_size: number;
  total: number;
  total_pages: number;
  counts: {
    all: number;
    fraud: number;
    legit: number;
  };
}

export interface OverviewResponse {
  model_loaded: boolean;
  dataset: {
    total: number;
    fraud: number;
    legit: number;
    fraud_rate: number;
    source_total: number;
    source_fraud_rate: number;
  };
  metrics: Record<string, number>;
  preview_transactions: TransactionSummary[];
}

export interface PredictionResult {
  prediction_class: number;
  probability: number;
  risk_level: 'Low' | 'Medium' | 'High';
  risk_color: string;
  shap_waterfall_base64: string;
}

export interface MetricsResponse {
  best_xgb_metrics: Record<string, number>;
  baselines: Array<Record<string, string | number | null>>;
  thresholds: Array<Record<string, string | number | null>>;
}

export interface ToastItem {
  id: number;
  message: string;
  tone?: 'info' | 'success' | 'error';
}

export interface ThresholdGridPoint {
  threshold: number;
  precision: number;
  recall: number;
  f1: number;
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface EvaluationChartsResponse {
  roc_auc: number;
  pr_auc: number;
  brier_score: number;
  sample_size: number;
  roc_curve: Array<{ fpr: number; tpr: number; baseline: number }>;
  pr_curve: Array<{ recall: number; precision: number }>;
  calibration_curve: Array<{ predicted: number; actual: number; ideal: number }>;
  threshold_grid: ThresholdGridPoint[];
}

export interface ExplainabilityChartsResponse {
  gain_importance: Array<{ feature: string; gain: number; normalized: number }>;
  global_shap: Array<{
    feature: string;
    mean_abs: number;
    fraud_direction: number;
    normalized: number;
  }>;
  sample_fraud: {
    tx_id: number;
    amount: number;
    base_value: number;
    final_value: number;
    contributions: Array<{ feature: string; raw_value: number; shap: number }>;
  };
  sample_count: number;
}
