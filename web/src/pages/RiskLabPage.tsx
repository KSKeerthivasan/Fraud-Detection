import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  Maximize2,
  RotateCcw,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import { api } from '../api';
import type { PredictionResult } from '../types';

interface RiskLabPageProps {
  prefill: { features: Record<string, number>; txId?: number } | null;
  onOpenLightbox: (src: string, title: string) => void;
  onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

function makeDefaultFeatures(): Record<string, number> {
  const f: Record<string, number> = { Time: 50000, Amount: 50 };
  for (let i = 1; i <= 28; i++) f[`V${i}`] = 0;
  return f;
}

const FRAUD_PRESET: Record<string, number> = {
  ...makeDefaultFeatures(),
  Time: 406,
  Amount: 192.5,
  V1: -2.31,
  V2: 1.95,
  V3: -1.61,
  V4: 3.99,
  V10: -2.77,
  V12: -4.42,
  V14: -5.34,
  V17: -2.83,
};

const NORMAL_PRESET: Record<string, number> = {
  ...makeDefaultFeatures(),
  Time: 52000,
  Amount: 24.99,
  V1: 1.19,
  V2: 0.26,
  V3: 0.17,
  V4: 0.45,
  V12: 0.21,
  V14: -0.14,
  V17: 0.11,
};

export function RiskLabPage({ prefill, onOpenLightbox, onToast }: RiskLabPageProps) {
  const [features, setFeatures] = useState<Record<string, number>>(makeDefaultFeatures);
  const [sourceLabel, setSourceLabel] = useState<string>('Custom Input');
  const [featureQuery, setFeatureQuery] = useState('');
  const [scoring, setScoring] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (prefill) {
      setFeatures({ ...makeDefaultFeatures(), ...prefill.features });
      setSourceLabel(prefill.txId ? `Pre-filled from TX #${prefill.txId}` : 'Pre-filled Sample');
      setResult(null);
      setError(null);
    }
  }, [prefill]);

  const setField = (key: string, value: string) => {
    const num = value === '' ? 0 : parseFloat(value);
    setFeatures((prev) => ({ ...prev, [key]: Number.isFinite(num) ? num : 0 }));
  };

  const handleScore = async () => {
    setScoring(true);
    setError(null);
    try {
      const res = await api.predict(features);
      setResult(res);
      onToast(`Scored: ${res.risk_level} Risk (${(res.probability * 100).toFixed(2)}%)`, 'success');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed');
    } finally {
      setScoring(false);
    }
  };

  const visibleVKeys = Array.from({ length: 28 }, (_, idx) => `V${idx + 1}`).filter((k) =>
    featureQuery.trim() ? k.toLowerCase().includes(featureQuery.trim().toLowerCase()) : true
  );

  const probPct = result ? Math.round(result.probability * 10000) / 100 : null;
  const shapSrc = result ? `data:image/png;base64,${result.shap_waterfall_base64}` : null;

  return (
    <div className="grid grid-cols-1 gap-5 xl:grid-cols-12 animate-fade-in">
      {/* Left: Feature Studio */}
      <div className="space-y-4 xl:col-span-7">
        <div className="rounded-xl border border-hairline bg-surface p-4">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline pb-3">
            <div>
              <h2 className="font-display text-sm font-semibold text-ink">
                Manual Inference Studio
              </h2>
              <p className="text-xs text-inkMuted">
                Source: <span className="font-mono text-ink">{sourceLabel}</span>
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => {
                  setFeatures({ ...NORMAL_PRESET });
                  setSourceLabel('Preset: Normal Transaction');
                  setResult(null);
                }}
                className="rounded-lg border border-status-safe/30 bg-status-safe/10 px-2.5 py-1.5 text-[11px] font-semibold text-[#4ADE80] hover:bg-status-safe/20"
              >
                Load Normal
              </button>
              <button
                type="button"
                onClick={() => {
                  setFeatures({ ...FRAUD_PRESET });
                  setSourceLabel('Preset: High-Risk Fraud');
                  setResult(null);
                }}
                className="rounded-lg border border-status-fraudBright/35 bg-status-fraud/15 px-2.5 py-1.5 text-[11px] font-semibold text-[#FDA4AF] hover:bg-status-fraud/25"
              >
                Load Fraud
              </button>
              <button
                type="button"
                onClick={() => {
                  setFeatures(makeDefaultFeatures());
                  setSourceLabel('Reset to Defaults');
                  setResult(null);
                }}
                className="inline-flex items-center gap-1 rounded-lg border border-borderStrong bg-track px-2.5 py-1.5 text-[11px] font-medium text-inkMuted hover:text-ink"
              >
                <RotateCcw className="h-3 w-3" /> Reset
              </button>
            </div>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            <label className="block">
              <span className="mb-1 block text-[11px] font-semibold uppercase tracking-wider text-inkMuted">
                Time (seconds offset)
              </span>
              <input
                type="number"
                step="100"
                value={features.Time}
                onChange={(e) => setField('Time', e.target.value)}
                className="h-10 w-full rounded-lg border border-borderStrong bg-track px-3 font-mono text-sm tabular-nums text-ink focus:border-accent-blue focus:outline-none"
              />
            </label>
            <label className="block">
              <span className="mb-1 block text-[11px] font-semibold uppercase tracking-wider text-inkMuted">
                Amount (USD)
              </span>
              <input
                type="number"
                step="0.01"
                value={features.Amount}
                onChange={(e) => setField('Amount', e.target.value)}
                className="h-10 w-full rounded-lg border border-borderStrong bg-track px-3 font-mono text-sm tabular-nums text-ink focus:border-accent-blue focus:outline-none"
              />
            </label>
          </div>

          <div className="mt-5 flex flex-wrap items-center justify-between gap-2">
            <span className="text-[11px] font-semibold uppercase tracking-[0.07em] text-inkMuted">
              PCA Components (V1 – V28)
            </span>
            <input
              value={featureQuery}
              onChange={(e) => setFeatureQuery(e.target.value)}
              placeholder="Filter e.g. V14..."
              className="h-8 w-36 rounded-md border border-hairline bg-track px-2.5 text-xs text-ink placeholder:text-inkMuted focus:border-accent-blue focus:outline-none"
            />
          </div>

          <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-4 md:grid-cols-4">
            {visibleVKeys.map((key) => {
              const val = features[key] ?? 0;
              const isHighRisk =
                ((key === 'V14' || key === 'V17' || key === 'V12') && val < -2) ||
                (key === 'V4' && val > 2);
              return (
                <label
                  key={key}
                  className={`block rounded-lg border p-2 transition ${
                    isHighRisk
                      ? 'border-status-fraudBright/40 bg-status-fraud/[0.08]'
                      : 'border-hairline bg-track'
                  }`}
                >
                  <span className="mb-1 flex items-center justify-between text-[10px] font-semibold uppercase tracking-wider text-inkMuted">
                    {key}
                    {isHighRisk && (
                      <span className="h-1.5 w-1.5 rounded-full bg-status-fraudBright" />
                    )}
                  </span>
                  <input
                    type="number"
                    step="0.05"
                    value={val}
                    onChange={(e) => setField(key, e.target.value)}
                    className="w-full bg-transparent font-mono text-xs font-medium tabular-nums text-ink focus:outline-none"
                  />
                </label>
              );
            })}
          </div>
        </div>
      </div>

      {/* Right: Sticky Live Scoring Panel */}
      <div className="xl:col-span-5">
        <div className="sticky top-[72px] space-y-4 rounded-xl border border-hairline bg-surface p-5">
          <div>
            <h2 className="font-display text-sm font-semibold text-ink">
              Real-Time Scoring Panel
            </h2>
            <p className="text-xs text-inkMuted">
              Sends all 30 raw features to <code className="font-mono text-accent-teal">POST /predict</code> and returns calibrated risk + SHAP.
            </p>
          </div>

          <button
            type="button"
            onClick={handleScore}
            disabled={scoring}
            className="flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-[#FAFAFA] px-4 text-sm font-semibold text-[#09090B] transition hover:bg-[#E4E4E7] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 disabled:opacity-60"
          >
            <Sparkles className={`h-4 w-4 ${scoring ? 'animate-spin' : ''}`} />
            {scoring ? 'Running XGBoost + SHAP...' : 'Run Fraud Detection'}
          </button>

          {error && (
            <div className="rounded-lg border border-status-fraudBright/40 bg-status-fraud/10 px-3.5 py-2.5 text-xs text-[#FECDD3]">
              {error}
            </div>
          )}

          {!result && !error && (
            <div className="rounded-xl border border-dashed border-borderStrong bg-track px-4 py-10 text-center">
              <div className="text-sm font-medium text-ink">Ready to score</div>
              <p className="mt-1 text-xs text-inkMuted">
                Choose a preset or tweak any V-feature, then click{' '}
                <strong>Run Fraud Detection</strong>.
              </p>
            </div>
          )}

          {result && (
            <div className="space-y-4 animate-fade-in">
              <div
                className={`rounded-xl border border-l-4 p-4 ${
                  result.prediction_class === 1
                    ? 'border-status-fraudBright/40 border-l-status-fraudBright bg-status-fraud/15'
                    : 'border-status-safe/35 border-l-status-safe bg-status-safe/10'
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5">
                    {result.prediction_class === 1 ? (
                      <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-[#FDA4AF]" />
                    ) : (
                      <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-[#4ADE80]" />
                    )}
                    <div>
                      <div className="font-display text-base font-bold text-ink">
                        {result.prediction_class === 1 ? 'Fraud Detected' : 'Legitimate'}
                      </div>
                      <div className="text-xs text-ink/80">
                        Risk Tier: <strong>{result.risk_level}</strong>
                      </div>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="font-mono text-2xl font-semibold tabular-nums text-ink">
                      {probPct?.toFixed(2)}%
                    </div>
                    <div className="text-[10px] uppercase tracking-wider text-inkMuted">
                      Calibrated Prob.
                    </div>
                  </div>
                </div>

                <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-[#1F2A3C]">
                  <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{
                      width: `${Math.min(100, Math.max(2, probPct ?? 0))}%`,
                      background:
                        result.risk_level === 'High'
                          ? '#EF4444'
                          : result.risk_level === 'Medium'
                            ? '#F59E0B'
                            : '#22C55E',
                    }}
                  />
                </div>
              </div>

              {shapSrc && (
                <div className="overflow-hidden rounded-xl border border-hairline bg-track">
                  <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2">
                    <span className="text-[11px] font-semibold uppercase tracking-wider text-inkMuted">
                      Local SHAP Waterfall
                    </span>
                    <button
                      type="button"
                      onClick={() => onOpenLightbox(shapSrc, 'Manual Risk Lab — SHAP Waterfall')}
                      className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-inkMuted hover:bg-elevated hover:text-ink"
                    >
                      <Maximize2 className="h-3 w-3" /> Expand
                    </button>
                  </div>
                  <button
                    type="button"
                    onClick={() => onOpenLightbox(shapSrc, 'Manual Risk Lab — SHAP Waterfall')}
                    className="block w-full bg-[#111113] p-2"
                  >
                    <img src={shapSrc} alt="SHAP Waterfall" className="w-full rounded-md" />
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
