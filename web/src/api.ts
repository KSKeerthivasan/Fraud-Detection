import type {
  EvaluationChartsResponse,
  ExplainabilityChartsResponse,
  MetricsResponse,
  OverviewResponse,
  PredictionResult,
  TransactionDetail,
  TransactionsResponse,
} from './types';

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => fetchJson<{ status: string; model_loaded: boolean }>('/health'),

  overview: () => fetchJson<OverviewResponse>('/api/overview'),

  transactions: (params: {
    search?: string;
    class_filter?: 'all' | 'fraud' | 'legit';
    min_amount?: string;
    max_amount?: string;
    sort_by?: string;
    sort_dir?: 'asc' | 'desc';
    page?: number;
    page_size?: number;
  }) => {
    const sp = new URLSearchParams();
    if (params.search) sp.set('search', params.search);
    if (params.class_filter) sp.set('class_filter', params.class_filter);
    if (params.min_amount) sp.set('min_amount', params.min_amount);
    if (params.max_amount) sp.set('max_amount', params.max_amount);
    if (params.sort_by) sp.set('sort_by', params.sort_by);
    if (params.sort_dir) sp.set('sort_dir', params.sort_dir);
    if (params.page) sp.set('page', String(params.page));
    if (params.page_size) sp.set('page_size', String(params.page_size));
    return fetchJson<TransactionsResponse>(`/api/transactions?${sp.toString()}`);
  },

  transactionDetail: (txId: number) =>
    fetchJson<TransactionDetail>(`/api/transactions/${txId}`),

  predict: (features: Record<string, number>) =>
    fetchJson<PredictionResult>('/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(features),
    }),

  metrics: () => fetchJson<MetricsResponse>('/api/metrics'),

  evaluationCharts: () => fetchJson<EvaluationChartsResponse>('/api/charts/evaluation'),

  explainabilityCharts: () =>
    fetchJson<ExplainabilityChartsResponse>('/api/charts/explainability'),

  figureUrl: (filename: string) => `/api/figures/${encodeURIComponent(filename)}`,
};
