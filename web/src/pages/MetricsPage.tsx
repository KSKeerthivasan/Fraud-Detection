import { useEffect, useMemo, useState } from 'react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  PolarAngleAxis,
  PolarGrid,
  Radar,
  RadarChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api';
import type { EvaluationChartsResponse, MetricsResponse } from '../types';

interface MetricsPageProps {
  metrics: MetricsResponse | null;
  loading: boolean;
  onOpenLightbox: (src: string, title: string) => void;
}

const DARK_TOOLTIP = {
  backgroundColor: '#111113',
  border: '1px solid rgba(255,255,255,0.12)',
  borderRadius: '8px',
  fontSize: '12px',
  color: '#FAFAFA',
};

export function MetricsPage({ metrics, loading }: MetricsPageProps) {
  const [evalCharts, setEvalCharts] = useState<EvaluationChartsResponse | null>(null);
  const [chartError, setChartError] = useState<string | null>(null);
  const [thrIdx, setThrIdx] = useState(8); // default 0.50 in 0.10..0.90 step 0.05

  useEffect(() => {
    let cancelled = false;
    api
      .evaluationCharts()
      .then((res) => {
        if (!cancelled) {
          setEvalCharts(res);
          const halfIdx = res.threshold_grid.findIndex((p) => Math.abs(p.threshold - 0.5) < 0.01);
          if (halfIdx >= 0) setThrIdx(halfIdx);
        }
      })
      .catch((err: Error) => {
        if (!cancelled) setChartError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const grid = evalCharts?.threshold_grid ?? [];
  const activePoint = grid[Math.min(thrIdx, Math.max(0, grid.length - 1))];

  const baselines = metrics?.baselines ?? [];
  const metricKeys = ['Precision', 'Recall', 'F1 Score', 'ROC-AUC', 'PR-AUC', 'Brier Score'];
  const bestValues = useMemo(() => {
    const best: Record<string, number> = {};
    for (const k of metricKeys) {
      const vals = baselines.map((r) => Number(r[k])).filter((n) => Number.isFinite(n));
      if (vals.length === 0) continue;
      best[k] = k === 'Brier Score' ? Math.min(...vals) : Math.max(...vals);
    }
    return best;
  }, [baselines]);

  // Bonus Model Comparison Radar (pin/340232946872452462)
  const radarData = useMemo(() => {
    if (baselines.length === 0) return [];
    const xgb = baselines.find((b) => String(b['Model'] ?? '').toLowerCase().includes('tuned'))
      ?? baselines.find((b) => String(b['Model'] ?? '').toLowerCase().includes('xgboost'));
    const rf = baselines.find((b) => String(b['Model'] ?? '').toLowerCase().includes('random forest'));
    if (!xgb || !rf) return [];
    return ['Precision', 'Recall', 'F1 Score', 'ROC-AUC', 'PR-AUC'].map((m) => ({
      metric: m,
      XGBoost: Number(xgb[m] ?? 0),
      'Random Forest': Number(rf[m] ?? 0),
    }));
  }, [baselines]);

  const cmTotal = activePoint
    ? Math.max(1, activePoint.tn + activePoint.fp + activePoint.fn + activePoint.tp)
    : 1;

  const pct = (n: number) => `${((n / cmTotal) * 100).toFixed(2)}%`;

  return (
    <div className="space-y-5 animate-fade-in">
      {/* Baseline Model Comparison Table */}
      <div className="overflow-hidden rounded-xl border border-white/[0.07] bg-surface">
        <div className="border-b border-white/[0.07] px-5 py-3.5">
          <h2 className="font-display text-sm font-semibold text-ink">
            Baseline Model Comparison
          </h2>
          <p className="text-xs text-inkMuted">
            Evaluated post-Bayesian recalibration on the identical stratified test split.
          </p>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead className="border-b border-white/[0.07] bg-[#141416]">
              <tr>
                <th className="px-4 py-2.5 text-[11px] font-semibold uppercase tracking-[0.06em] text-inkMuted">
                  Model
                </th>
                {metricKeys.map((k) => (
                  <th
                    key={k}
                    className="px-4 py-2.5 text-right text-[11px] font-semibold uppercase tracking-[0.06em] text-inkMuted whitespace-nowrap"
                  >
                    {k}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-white/[0.06]">
              {loading && (
                <tr>
                  <td colSpan={7} className="p-4">
                    <div className="skeleton h-20 w-full rounded" />
                  </td>
                </tr>
              )}
              {!loading &&
                baselines.map((row, idx) => {
                  const name = String(row['Model'] ?? `Model ${idx + 1}`);
                  const isTuned = name.toLowerCase().includes('tuned');
                  return (
                    <tr
                      key={name}
                      className={`transition hover:bg-elevated ${isTuned ? 'bg-white/[0.03]' : ''}`}
                    >
                      <td
                        className={`px-4 py-3 text-sm font-medium text-ink whitespace-nowrap ${
                          isTuned ? 'border-l-[3px] border-l-[#FAFAFA]' : 'border-l-[3px] border-l-transparent'
                        }`}
                      >
                        {name}
                        {isTuned && (
                          <span className="ml-2 rounded-full border border-white/15 bg-white/10 px-2 py-0.5 text-[10px] font-semibold uppercase text-ink">
                            Active
                          </span>
                        )}
                      </td>
                      {metricKeys.map((k) => {
                        const val = Number(row[k]);
                        const isBest = Number.isFinite(val) && Math.abs(val - bestValues[k]) < 1e-6;
                        const isBrier = k === 'Brier Score';
                        return (
                          <td
                            key={k}
                            className="px-4 py-3 text-right font-mono text-xs tabular-nums whitespace-nowrap"
                          >
                            <span
                              className={
                                isBest
                                  ? isBrier
                                    ? 'rounded-md border border-[#22C55E]/30 bg-[#22C55E]/10 px-2 py-0.5 font-semibold text-[#4ADE80]'
                                    : 'rounded-md border border-white/15 bg-white/10 px-2 py-0.5 font-semibold text-ink'
                                  : 'text-inkMuted'
                              }
                            >
                              {Number.isFinite(val) ? val.toFixed(4) : '—'}
                            </span>
                          </td>
                        );
                      })}
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </div>

      {chartError && (
        <div className="rounded-xl border border-[#EF4444]/35 bg-[#EF4444]/10 px-4 py-3 text-xs text-[#FCA5A5]">
          Failed to load live evaluation curves: {chartError} (ensure FastAPI is restarted on port 8000).
        </div>
      )}

      {/* Interactive Threshold Sensitivity Simulator */}
      <div className="rounded-xl border border-white/[0.07] bg-surface p-5">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="font-display text-sm font-semibold text-ink">
              Threshold Sensitivity Simulator
            </h2>
            <p className="text-xs text-inkMuted">
              Drag the slider to update both the metric curves and the live Confusion Matrix below.
            </p>
          </div>
          {activePoint && (
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums">
              <span className="rounded-md border border-white/15 bg-[#FAFAFA] px-2.5 py-1 font-semibold text-[#09090B]">
                θ = {activePoint.threshold.toFixed(2)}
              </span>
              <span className="rounded-md border border-white/10 bg-[#1C1C1F] px-2.5 py-1 text-ink">
                P {activePoint.precision.toFixed(4)}
              </span>
              <span className="rounded-md border border-[#22C55E]/25 bg-[#22C55E]/10 px-2.5 py-1 text-[#4ADE80]">
                R {activePoint.recall.toFixed(4)}
              </span>
              <span className="rounded-md border border-white/10 bg-[#1C1C1F] px-2.5 py-1 text-[#D4D4D8]">
                F1 {activePoint.f1.toFixed(4)}
              </span>
            </div>
          )}
        </div>

        {grid.length > 1 && (
          <div className="mt-4">
            <input
              type="range"
              min={0}
              max={grid.length - 1}
              step={1}
              value={Math.min(thrIdx, grid.length - 1)}
              onChange={(e) => setThrIdx(Number(e.target.value))}
              aria-label="Decision threshold selector"
              className="w-full accent-[#FAFAFA]"
            />
          </div>
        )}

        <div className="mt-4 h-60 w-full">
          {grid.length > 0 ? (
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={grid}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
                <XAxis
                  dataKey="threshold"
                  tickFormatter={(v) => Number(v).toFixed(2)}
                  tick={{ fill: '#71717A', fontSize: 11 }}
                  axisLine={{ stroke: 'rgba(255,255,255,0.08)' }}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 1]}
                  tick={{ fill: '#71717A', fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip contentStyle={DARK_TOOLTIP} />
                <Legend wrapperStyle={{ fontSize: '11px', color: '#8B8B94' }} />
                {activePoint && (
                  <ReferenceLine x={activePoint.threshold} stroke="rgba(255,255,255,0.45)" strokeDasharray="3 3" />
                )}
                <Line type="monotone" dataKey="precision" name="Precision" stroke="#FAFAFA" strokeWidth={2} dot={false} activeDot={{ r: 4, fill: '#FAFAFA' }} />
                <Line type="monotone" dataKey="recall" name="Recall" stroke="#22C55E" strokeWidth={2} dot={false} activeDot={{ r: 4, fill: '#22C55E' }} />
                <Line type="monotone" dataKey="f1" name="F1 Score" stroke="#A1A1AA" strokeWidth={1.75} dot={false} activeDot={{ r: 4, fill: '#A1A1AA' }} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="skeleton h-full w-full rounded-lg" />
          )}
        </div>
      </div>

      {/* 2x2 Obsidian Evaluation Grid (Replaces all 4 white PNGs!) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {/* 1. Live 2x2 Confusion Matrix Heatmap (pin/424816177368936336 + pin/596797388165022286) */}
        <div className="flex flex-col rounded-xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-4 flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-sm font-semibold text-ink">Confusion Matrix</h3>
              <p className="text-xs text-inkMuted">
                Live breakdown at threshold <span className="font-mono text-ink">{activePoint?.threshold.toFixed(2) ?? '0.50'}</span>
              </p>
            </div>
            <span className="rounded-md border border-white/10 bg-[#1C1C1F] px-2 py-0.5 font-mono text-[11px] tabular-nums text-inkMuted">
              n = {evalCharts?.sample_size.toLocaleString() ?? '—'}
            </span>
          </div>

          {!activePoint ? (
            <div className="skeleton h-60 w-full rounded-lg" />
          ) : (
            <div className="flex flex-1 flex-col justify-center">
              <div className="grid grid-cols-[76px_1fr_1fr] gap-2 text-center">
                <div />
                <div className="pb-1 text-[10px] font-semibold uppercase tracking-[0.07em] text-[#71717A]">
                  Pred: Legit
                </div>
                <div className="pb-1 text-[10px] font-semibold uppercase tracking-[0.07em] text-[#71717A]">
                  Pred: Fraud
                </div>

                <div className="flex items-center justify-end pr-2 text-[10px] font-semibold uppercase tracking-[0.07em] text-[#71717A]">
                  Actual Legit
                </div>
                <div className="flex flex-col items-center justify-center rounded-lg border border-[#22C55E]/25 bg-[#22C55E]/[0.14] py-7 transition hover:bg-[#22C55E]/[0.20]">
                  <span className="font-mono text-2xl font-semibold tabular-nums text-[#FAFAFA]">
                    {activePoint.tn.toLocaleString()}
                  </span>
                  <span className="mt-1 text-[11px] text-[#4ADE80]">True Neg &middot; {pct(activePoint.tn)}</span>
                </div>
                <div className="flex flex-col items-center justify-center rounded-lg border border-[#EF4444]/25 bg-[#EF4444]/[0.10] py-7 transition hover:bg-[#EF4444]/[0.16]">
                  <span className="font-mono text-2xl font-semibold tabular-nums text-[#FAFAFA]">
                    {activePoint.fp.toLocaleString()}
                  </span>
                  <span className="mt-1 text-[11px] text-[#FCA5A5]">False Pos &middot; {pct(activePoint.fp)}</span>
                </div>

                <div className="flex items-center justify-end pr-2 text-[10px] font-semibold uppercase tracking-[0.07em] text-[#71717A]">
                  Actual Fraud
                </div>
                <div className="flex flex-col items-center justify-center rounded-lg border border-[#EF4444]/25 bg-[#EF4444]/[0.10] py-7 transition hover:bg-[#EF4444]/[0.16]">
                  <span className="font-mono text-2xl font-semibold tabular-nums text-[#FAFAFA]">
                    {activePoint.fn.toLocaleString()}
                  </span>
                  <span className="mt-1 text-[11px] text-[#FCA5A5]">False Neg &middot; {pct(activePoint.fn)}</span>
                </div>
                <div className="flex flex-col items-center justify-center rounded-lg border border-[#22C55E]/35 bg-[#22C55E]/[0.22] py-7 transition hover:bg-[#22C55E]/[0.28]">
                  <span className="font-mono text-2xl font-semibold tabular-nums text-[#FAFAFA]">
                    {activePoint.tp.toLocaleString()}
                  </span>
                  <span className="mt-1 text-[11px] text-[#4ADE80]">True Pos &middot; {pct(activePoint.tp)}</span>
                </div>
              </div>

              <div className="mt-4 flex items-center justify-end gap-1.5 text-[10px] text-[#71717A]">
                <span>Correct</span>
                <span className="h-2.5 w-2.5 rounded-sm bg-[#22C55E]/20 border border-[#22C55E]/35" />
                <span className="h-2.5 w-2.5 rounded-sm bg-[#22C55E]/40" />
                <span className="ml-3">Error</span>
                <span className="h-2.5 w-2.5 rounded-sm bg-[#EF4444]/20 border border-[#EF4444]/35" />
                <span className="h-2.5 w-2.5 rounded-sm bg-[#EF4444]/40" />
              </div>
            </div>
          )}
        </div>

        {/* 2. ROC Curve — Monochrome Obsidian Area (pin/350577152266452519) */}
        <div className="flex flex-col rounded-xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-sm font-semibold text-ink">ROC Curve</h3>
              <p className="text-xs text-inkMuted">True positive vs false positive rate across thresholds</p>
            </div>
            <span className="rounded-md border border-[#22C55E]/25 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums text-[#4ADE80]">
              AUC {evalCharts?.roc_auc.toFixed(4) ?? '—'}
            </span>
          </div>
          <div className="h-64 w-full">
            {evalCharts ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={evalCharts.roc_curve}>
                  <defs>
                    <linearGradient id="rocFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#E4E4E7" stopOpacity={0.18} />
                      <stop offset="100%" stopColor="#E4E4E7" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
                  <XAxis dataKey="fpr" tick={{ fill: '#71717A', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 1]} tick={{ fill: '#71717A', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={DARK_TOOLTIP} />
                  <Line type="linear" dataKey="baseline" name="Random" stroke="#3F3F46" strokeDasharray="4 4" dot={false} />
                  <Area
                    type="monotone"
                    dataKey="tpr"
                    name="TPR"
                    stroke="#FAFAFA"
                    strokeWidth={1.85}
                    fill="url(#rocFill)"
                    activeDot={{ r: 4, fill: '#FAFAFA', stroke: '#09090B', strokeWidth: 2 }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="skeleton h-full w-full rounded-lg" />
            )}
          </div>
        </div>

        {/* 3. Precision-Recall Curve — Coral/Red Area (pin/219691288069228633 + pin/336995984604467840) */}
        <div className="flex flex-col rounded-xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-sm font-semibold text-ink">Precision–Recall Curve</h3>
              <p className="text-xs text-inkMuted">Primary evaluation curve for extreme class imbalance</p>
            </div>
            <span className="rounded-md border border-[#EF4444]/30 bg-[#EF4444]/10 px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums text-[#FCA5A5]">
              PR-AUC {evalCharts?.pr_auc.toFixed(4) ?? '—'}
            </span>
          </div>
          <div className="h-64 w-full">
            {evalCharts ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={evalCharts.pr_curve}>
                  <defs>
                    <linearGradient id="prFill" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#EF4444" stopOpacity={0.22} />
                      <stop offset="100%" stopColor="#EF4444" stopOpacity={0} />
                    </linearGradient>
                  </defs>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
                  <XAxis dataKey="recall" tick={{ fill: '#71717A', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 1]} tick={{ fill: '#71717A', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={DARK_TOOLTIP} />
                  <Area
                    type="stepAfter"
                    dataKey="precision"
                    name="Precision"
                    stroke="#EF4444"
                    strokeWidth={1.85}
                    fill="url(#prFill)"
                    activeDot={{ r: 4, fill: '#EF4444', stroke: '#09090B', strokeWidth: 2 }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="skeleton h-full w-full rounded-lg" />
            )}
          </div>
        </div>

        {/* 4. Probability Calibration Curve */}
        <div className="flex flex-col rounded-xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-3 flex items-start justify-between gap-2">
            <div>
              <h3 className="font-display text-sm font-semibold text-ink">Probability Calibration</h3>
              <p className="text-xs text-inkMuted">Predicted probability vs observed fraud rate post-Bayes</p>
            </div>
            <span className="rounded-md border border-[#22C55E]/25 bg-[#22C55E]/10 px-2 py-0.5 font-mono text-[11px] font-semibold tabular-nums text-[#4ADE80]">
              Brier {evalCharts?.brier_score.toFixed(4) ?? '—'}
            </span>
          </div>
          <div className="h-64 w-full">
            {evalCharts ? (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={evalCharts.calibration_curve}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.06)" vertical={false} />
                  <XAxis dataKey="predicted" tick={{ fill: '#71717A', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 1]} tick={{ fill: '#71717A', fontSize: 10 }} axisLine={false} tickLine={false} />
                  <Tooltip contentStyle={DARK_TOOLTIP} />
                  <Line type="linear" dataKey="ideal" name="Perfect" stroke="#3F3F46" strokeDasharray="4 4" dot={false} />
                  <Line
                    type="monotone"
                    dataKey="actual"
                    name="Observed"
                    stroke="#FAFAFA"
                    strokeWidth={2}
                    dot={{ r: 3.5, fill: '#FAFAFA', stroke: '#09090B', strokeWidth: 1.5 }}
                    activeDot={{ r: 5, fill: '#22C55E' }}
                  />
                </LineChart>
              </ResponsiveContainer>
            ) : (
              <div className="skeleton h-full w-full rounded-lg" />
            )}
          </div>
        </div>
      </div>

      {/* Bonus: Dual-Model Dark Radar Comparison (pin/340232946872452462) */}
      {radarData.length > 0 && (
        <div className="rounded-xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <h3 className="font-display text-sm font-semibold text-ink">
                Model Fingerprint Comparison (Radar)
              </h3>
              <p className="text-xs text-inkMuted">
                XGBoost vs Random Forest across core imbalanced classification metrics
              </p>
            </div>
          </div>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart data={radarData}>
                <PolarGrid stroke="rgba(255,255,255,0.08)" />
                <PolarAngleAxis dataKey="metric" tick={{ fill: '#A1A1AA', fontSize: 11 }} />
                <Tooltip contentStyle={DARK_TOOLTIP} />
                <Legend wrapperStyle={{ fontSize: '11px', color: '#8B8B94' }} />
                <Radar name="XGBoost" dataKey="XGBoost" stroke="#22C55E" fill="#22C55E" fillOpacity={0.16} strokeWidth={2} />
                <Radar name="Random Forest" dataKey="Random Forest" stroke="#EF4444" fill="#EF4444" fillOpacity={0.12} strokeWidth={1.75} />
              </RadarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </div>
  );
}
