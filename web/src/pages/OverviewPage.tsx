import { ArrowRight, ShieldAlert, SlidersHorizontal } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { TransactionTable } from '../components/TransactionTable';
import type { MetricsResponse, OverviewResponse, RouteId, TransactionSummary } from '../types';

interface OverviewPageProps {
  overview: OverviewResponse | null;
  metrics: MetricsResponse | null;
  loading: boolean;
  selectedTxId: number | null;
  onSelectTx: (tx: TransactionSummary) => void;
  onNavigate: (route: RouteId, opts?: { classFilter?: 'all' | 'fraud' | 'legit' }) => void;
}

export function OverviewPage({
  overview,
  metrics,
  loading,
  selectedTxId,
  onSelectTx,
  onNavigate,
}: OverviewPageProps) {
  const m = overview?.metrics ?? {};
  const kpis = [
    {
      label: 'Precision',
      value: m['Precision'] !== undefined ? m['Precision'].toFixed(4) : '—',
      sub: '@ threshold 0.50',
      accent: 'border-t-white/25',
      pill: 'Low FP',
      pillTone: 'text-[#4ADE80] bg-[#22C55E]/10 border-[#22C55E]/25',
    },
    {
      label: 'Recall',
      value: m['Recall'] !== undefined ? m['Recall'].toFixed(4) : '—',
      sub: 'Fraud catch rate',
      accent: 'border-t-white/25',
      pill: 'Verified',
      pillTone: 'text-[#4ADE80] bg-[#22C55E]/10 border-[#22C55E]/25',
    },
    {
      label: 'F1 Score',
      value: m['F1 Score'] !== undefined ? m['F1 Score'].toFixed(4) : '—',
      sub: 'Harmonic mean',
      accent: 'border-t-white/25',
      pill: 'Balanced',
      pillTone: 'text-[#D4D4D8] bg-[#27272A] border-white/10',
    },
    {
      label: 'ROC-AUC',
      value: m['ROC-AUC'] !== undefined ? m['ROC-AUC'].toFixed(4) : '—',
      sub: 'Ranking power',
      accent: 'border-t-white/25',
      pill: 'Strong',
      pillTone: 'text-[#4ADE80] bg-[#22C55E]/10 border-[#22C55E]/25',
    },
    {
      label: 'PR-AUC',
      value: m['PR-AUC'] !== undefined ? m['PR-AUC'].toFixed(4) : '—',
      sub: 'Imbalanced metric',
      accent: 'border-t-white/25',
      pill: 'Primary',
      pillTone: 'text-[#FCD34D] bg-[#F59E0B]/10 border-[#F59E0B]/25',
    },
    {
      label: 'Brier Score',
      value: m['Brier Score'] !== undefined ? m['Brier Score'].toFixed(4) : '—',
      sub: 'Bayesian calib.',
      accent: 'border-t-white/25',
      pill: 'Calibrated',
      pillTone: 'text-[#4ADE80] bg-[#22C55E]/10 border-[#22C55E]/25',
    },
  ];

  const chartData = (metrics?.baselines ?? []).map((row) => ({
    name: String(row['Model'] ?? '').replace(' (Default)', '').replace(' (Tuned)', '*'),
    'F1 Score': Number(row['F1 Score'] ?? 0),
    'PR-AUC': Number(row['PR-AUC'] ?? 0),
    'ROC-AUC': Number(row['ROC-AUC'] ?? 0),
  }));

  return (
    <div className="space-y-6 animate-fade-in">
      {/* Executive summary strip */}
      <div className="flex flex-col gap-4 rounded-xl border border-hairline bg-surface p-5 lg:flex-row lg:items-center lg:justify-between">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-2 rounded-full border border-accent-teal/35 bg-accent-teal/10 px-2.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-[0.08em] text-[#5EEAD4]">
            XGBoost &middot; Bayesian Recalibrated &middot; TreeSHAP
          </div>
          <h1 className="font-display text-xl font-bold tracking-tight text-ink sm:text-2xl">
            Financial Fraud Command Center
          </h1>
          <p className="text-sm text-inkMuted">
            Monitoring{' '}
            <span className="font-mono font-medium tabular-nums text-ink">
              {overview ? overview.dataset.total.toLocaleString() : '—'}
            </span>{' '}
            held-out test transactions (
            <span className="font-mono font-medium tabular-nums text-[#FDA4AF]">
              {overview ? overview.dataset.fraud : '—'}
            </span>{' '}
            flagged fraud). Click any row below to open the live SHAP inspector drawer.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => onNavigate('transactions', { classFilter: 'fraud' })}
            className="inline-flex h-9 items-center gap-2 rounded-lg bg-[#FAFAFA] px-4 text-xs font-semibold text-[#09090B] transition hover:bg-[#E4E4E7] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40"
          >
            <ShieldAlert className="h-4 w-4" />
            Review Flagged Queue
          </button>
          <button
            type="button"
            onClick={() => onNavigate('lab')}
            className="inline-flex h-10 items-center gap-2 rounded-lg border border-borderStrong bg-track px-4 text-xs font-semibold text-ink transition hover:border-accent-blue hover:bg-elevated"
          >
            <SlidersHorizontal className="h-4 w-4 text-accent-teal" />
            Open Risk Lab
          </button>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {kpis.map((k) => (
          <div
            key={k.label}
            className={`rounded-xl border border-hairline border-t-2 ${k.accent} bg-surface p-4 transition hover:border-borderStrong hover:bg-elevated/60`}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-[10px] font-semibold uppercase tracking-[0.07em] text-inkMuted">
                {k.label}
              </span>
              <span className={`rounded-full border px-1.5 py-0.5 text-[9px] font-semibold uppercase tracking-wide ${k.pillTone}`}>
                {k.pill}
              </span>
            </div>
            {loading ? (
              <div className="skeleton mt-3 h-7 w-24 rounded" />
            ) : (
              <div className="mt-2 font-mono text-2xl font-semibold tabular-nums tracking-tight text-ink">
                {k.value}
              </div>
            )}
            <div className="mt-1 text-[11px] text-inkMuted">{k.sub}</div>
          </div>
        ))}
      </div>

      {/* Asymmetric middle row: Model Comparison Chart + Quick Dataset Health */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <div className="rounded-xl border border-hairline bg-surface p-4 xl:col-span-2">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-ink">
                Model Benchmark Comparison
              </h2>
              <p className="text-xs text-inkMuted">
                F1 Score, PR-AUC, and ROC-AUC post Bayesian recalibration (* = Tuned)
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('metrics')}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA]"
            >
              Full Metrics <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
          <div className="h-56 w-full">
            {chartData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} barGap={4}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#232326" vertical={false} />
                  <XAxis
                    dataKey="name"
                    tick={{ fill: '#8B8B94', fontSize: 11 }}
                    axisLine={{ stroke: '#232326' }}
                    tickLine={false}
                  />
                  <YAxis
                    domain={[0, 1]}
                    tick={{ fill: '#8B8B94', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#111113',
                      border: '1px solid #2E2E32',
                      borderRadius: '8px',
                      fontSize: '12px',
                      color: '#FAFAFA',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '11px', color: '#8B8B94', paddingTop: '6px' }} />
                  <Bar dataKey="F1 Score" fill="#FAFAFA" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="PR-AUC" fill="#A1A1AA" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="ROC-AUC" fill="#52525B" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            ) : (
              <div className="skeleton h-full w-full rounded-lg" />
            )}
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-hairline bg-surface p-4">
          <div>
            <h2 className="font-display text-sm font-semibold text-ink">
              Dataset Distribution
            </h2>
            <p className="text-xs text-inkMuted">
              Held-out stratified evaluation split vs source corpus
            </p>
            <div className="mt-4 space-y-3">
              <div className="rounded-lg border border-hairline bg-track p-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-inkMuted">Flagged Fraud (Class 1)</span>
                  <span className="font-mono font-semibold tabular-nums text-[#FDA4AF]">
                    {overview ? `${overview.dataset.fraud} (${overview.dataset.fraud_rate}%)` : '—'}
                  </span>
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#1F2A3C]">
                  <div
                    className="h-full rounded-full bg-status-fraudBright"
                    style={{ width: `${Math.min(100, Math.max(4, overview?.dataset.fraud_rate ?? 0))}%` }}
                  />
                </div>
              </div>
              <div className="rounded-lg border border-hairline bg-track p-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-inkMuted">Legitimate (Class 0)</span>
                  <span className="font-mono font-semibold tabular-nums text-[#4ADE80]">
                    {overview
                      ? `${overview.dataset.legit.toLocaleString()} (${(100 - overview.dataset.fraud_rate).toFixed(2)}%)`
                      : '—'}
                  </span>
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#1F2A3C]">
                  <div
                    className="h-full rounded-full bg-status-safe"
                    style={{ width: `${Math.max(5, 100 - (overview?.dataset.fraud_rate ?? 0))}%` }}
                  />
                </div>
              </div>
            </div>
          </div>

          <div className="mt-4 rounded-lg border border-hairline bg-track px-3 py-2.5 text-[11px] text-inkMuted">
            Source: <span className="text-ink">Kaggle Credit Card Fraud</span> &middot;{' '}
            <span className="font-mono tabular-nums text-ink">284,807</span> tx (
            <span className="font-mono text-[#FDBA74]">0.17%</span> true prior,{' '}
            <span className="font-mono">β = 0.00173</span>).
          </div>
        </div>
      </div>

      {/* Priority Triage Preview Table */}
      <div className="space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="font-display text-sm font-semibold text-ink">
              Priority Triage Queue
            </h2>
            <p className="text-xs text-inkMuted">
              Top anomalous fraud cases alongside baseline legitimate samples. Click any row to inspect &amp; score.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('transactions', { classFilter: 'all' })}
            className="inline-flex items-center gap-1 text-xs font-medium text-[#A1A1AA] hover:text-[#FAFAFA]"
          >
            View all transactions <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <TransactionTable
          rows={overview?.preview_transactions ?? []}
          loading={loading}
          selectedId={selectedTxId}
          onSelectRow={onSelectTx}
        />
      </div>
    </div>
  );
}
