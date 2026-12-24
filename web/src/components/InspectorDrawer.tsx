import { useEffect, useState } from 'react';
import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Copy,
  Maximize2,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  X,
} from 'lucide-react';
import { api } from '../api';
import type { PredictionResult, TransactionDetail } from '../types';

interface InspectorDrawerProps {
  txId: number | null;
  onClose: () => void;
  onPrev?: () => void;
  onNext?: () => void;
  hasPrev?: boolean;
  hasNext?: boolean;
  onOpenInLab: (features: Record<string, number>, txId: number) => void;
  onOpenLightbox: (src: string, title: string) => void;
  onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

export function InspectorDrawer({
  txId,
  onClose,
  onPrev,
  onNext,
  hasPrev,
  hasNext,
  onOpenInLab,
  onOpenLightbox,
  onToast,
}: InspectorDrawerProps) {
  const [detail, setDetail] = useState<TransactionDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [scoring, setScoring] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (txId === null) {
      setDetail(null);
      setPrediction(null);
      setError(null);
      return;
    }
    let cancelled = false;
    setLoadingDetail(true);
    setPrediction(null);
    setError(null);
    api
      .transactionDetail(txId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [txId]);

  const handleScore = async () => {
    if (!detail) return;
    setScoring(true);
    setError(null);
    try {
      const res = await api.predict(detail.features);
      setPrediction(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed');
    } finally {
      setScoring(false);
    }
  };

  const handleCopy = async (text: string, label: string) => {
    try {
      await navigator.clipboard.writeText(text);
      onToast(`${label} copied to clipboard`, 'success');
    } catch {
      onToast('Clipboard access unavailable', 'error');
    }
  };

  if (txId === null) return null;

  const isActualFraud = detail?.actual_class === 1;
  const probPct = prediction ? Math.round(prediction.probability * 10000) / 100 : null;
  const shapSrc = prediction
    ? `data:image/png;base64,${prediction.shap_waterfall_base64}`
    : null;

  return (
    <div
      className="fixed inset-0 z-40 flex justify-end"
      role="dialog"
      aria-modal="true"
      aria-label={`Transaction ${txId} Inspector`}
    >
      {/* Scrim */}
      <div className="fixed inset-0 bg-black/50 backdrop-blur-[1px] animate-fade-in" onClick={onClose} />

      {/* Slide-over drawer */}
      <aside className="relative z-10 flex h-full w-full max-w-[460px] flex-col border-l border-borderStrong bg-surface shadow-2xl animate-slide-in-right">
        {/* Drawer Header */}
        <div className="flex items-center justify-between gap-2 border-b border-hairline px-5 py-3.5">
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => handleCopy(String(txId), `TX #${txId}`)}
              title="Click to copy transaction ID"
              className="group inline-flex items-center gap-1.5 rounded-md bg-track border border-hairline px-2 py-1 font-mono text-sm font-semibold text-ink hover:border-accent-blue/50"
            >
              TX #{txId}
              <Copy className="h-3 w-3 text-inkMuted group-hover:text-ink" />
            </button>
            {detail &&
              (isActualFraud ? (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-status-fraudBright/35 bg-status-fraud/15 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-[#FDA4AF]">
                  <span className="h-1.5 w-1.5 rounded-full bg-status-fraudBright" />
                  Actual: Fraud
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-status-safe/30 bg-status-safe/10 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-[#4ADE80]">
                  <span className="h-1.5 w-1.5 rounded-full bg-status-safe" />
                  Actual: Legit
                </span>
              ))}
          </div>

          <div className="flex items-center gap-1">
            {onPrev && (
              <button
                type="button"
                onClick={onPrev}
                disabled={!hasPrev}
                aria-label="Previous transaction"
                title="Previous (K / ↑)"
                className="flex h-8 w-8 items-center justify-center rounded-md border border-hairline bg-track text-inkMuted hover:bg-elevated hover:text-ink disabled:opacity-30"
              >
                <ChevronLeft className="h-4 w-4" />
              </button>
            )}
            {onNext && (
              <button
                type="button"
                onClick={onNext}
                disabled={!hasNext}
                aria-label="Next transaction"
                title="Next (J / ↓)"
                className="flex h-8 w-8 items-center justify-center rounded-md border border-hairline bg-track text-inkMuted hover:bg-elevated hover:text-ink disabled:opacity-30"
              >
                <ChevronRight className="h-4 w-4" />
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close inspector"
              title="Close (Esc)"
              className="ml-1 flex h-8 w-8 items-center justify-center rounded-md border border-hairline bg-track text-inkMuted hover:bg-elevated hover:text-ink"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Scrollable body */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-5">
          {loadingDetail && (
            <div className="space-y-3">
              <div className="skeleton h-20 w-full rounded-xl" />
              <div className="skeleton h-24 w-full rounded-xl" />
              <div className="skeleton h-12 w-full rounded-xl" />
            </div>
          )}

          {error && (
            <div className="rounded-lg border border-status-fraudBright/40 bg-status-fraud/10 px-4 py-3 text-xs text-[#FECDD3]">
              {error}
            </div>
          )}

          {!loadingDetail && detail && (
            <>
              {/* Hero summary tiles */}
              <div className="grid grid-cols-2 gap-3">
                <div className="rounded-xl border border-hairline border-l-[3px] border-l-accent-blue bg-track p-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-[0.06em] text-inkMuted">
                    Amount
                  </div>
                  <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-ink">
                    ${detail.amount.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                  </div>
                  <div className="mt-0.5 text-[11px] text-inkMuted">USD Transaction</div>
                </div>
                <div className="rounded-xl border border-hairline bg-track p-3.5">
                  <div className="text-[10px] font-semibold uppercase tracking-[0.06em] text-inkMuted">
                    Time / Hour
                  </div>
                  <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-ink">
                    {detail.hour.toFixed(1)}h
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] tabular-nums text-inkMuted">
                    {Math.round(detail.time).toLocaleString()}s offset
                  </div>
                </div>
              </div>

              {/* Key PCA Risk Factors */}
              <div>
                <div className="mb-2.5 flex items-center justify-between">
                  <h3 className="text-[11px] font-semibold uppercase tracking-[0.08em] text-inkMuted">
                    Key PCA Risk Signals
                  </h3>
                  <span className="font-mono text-[11px] text-inkMuted">
                    Heuristic: {Math.round(detail.risk_signal)}%
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-2.5">
                  {[
                    { label: 'V14 · Impact', val: detail.v14, risk: detail.v14 < -2 },
                    { label: 'V17 · Anomaly', val: detail.v17, risk: detail.v17 < -2 },
                    { label: 'V12 · Variation', val: detail.v12, risk: detail.v12 < -2 },
                    { label: 'V4 · Sensitivity', val: detail.v4, risk: detail.v4 > 2 },
                  ].map((item) => (
                    <div
                      key={item.label}
                      className={`rounded-lg border p-3 ${
                        item.risk
                          ? 'border-status-fraudBright/35 bg-status-fraud/[0.08]'
                          : 'border-hairline bg-track'
                      }`}
                    >
                      <div className="text-[10px] font-medium uppercase tracking-wider text-inkMuted">
                        {item.label}
                      </div>
                      <div className="mt-1 flex items-baseline justify-between gap-2">
                        <span className="font-mono text-sm font-semibold tabular-nums text-ink">
                          {item.val.toFixed(3)}
                        </span>
                        <span
                          className={`inline-flex items-center gap-1 text-[10px] font-semibold uppercase ${
                            item.risk ? 'text-[#FDA4AF]' : 'text-[#4ADE80]'
                          }`}
                        >
                          <span
                            className={`h-1.5 w-1.5 rounded-full ${
                              item.risk ? 'bg-status-fraudBright' : 'bg-status-safe'
                            }`}
                          />
                          {item.risk ? 'Risk' : 'OK'}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Live Inference CTA */}
              <div className="space-y-3">
                <button
                  type="button"
                  onClick={handleScore}
                  disabled={scoring}
                  className="flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-[#FAFAFA] px-4 text-sm font-semibold text-[#09090B] shadow-sm transition hover:bg-[#E4E4E7] focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-white/40 disabled:opacity-60"
                >
                  <Sparkles className={`h-4 w-4 ${scoring ? 'animate-spin' : ''}`} />
                  {scoring ? 'Running XGBoost + SHAP...' : 'Score with XGBoost + SHAP'}
                </button>

                {prediction && (
                  <div className="space-y-3 animate-fade-in">
                    {/* Verdict Banner */}
                    <div
                      className={`rounded-xl border border-l-4 p-4 ${
                        prediction.prediction_class === 1
                          ? 'border-status-fraudBright/40 border-l-status-fraudBright bg-status-fraud/15'
                          : 'border-status-safe/35 border-l-status-safe bg-status-safe/10'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-start gap-2.5">
                          {prediction.prediction_class === 1 ? (
                            <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-[#FDA4AF]" />
                          ) : (
                            <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-[#4ADE80]" />
                          )}
                          <div>
                            <div className="font-display text-sm font-bold text-ink">
                              {prediction.prediction_class === 1
                                ? 'Fraudulent Transaction Detected'
                                : 'Legitimate Transaction'}
                            </div>
                            <div className="mt-0.5 text-xs text-ink/80">
                              Risk Level: <strong>{prediction.risk_level}</strong> &middot; Ground Truth:{' '}
                              <strong>
                                {prediction.prediction_class === detail.actual_class
                                  ? 'Match'
                                  : 'Mismatch'}
                              </strong>
                            </div>
                          </div>
                        </div>
                        <span className="font-mono text-lg font-semibold tabular-nums text-ink">
                          {probPct?.toFixed(2)}%
                        </span>
                      </div>

                      <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-[#1F2A3C]">
                        <div
                          className="h-full rounded-full transition-all duration-500"
                          style={{
                            width: `${Math.min(100, Math.max(2, probPct ?? 0))}%`,
                            background:
                              prediction.risk_level === 'High'
                                ? '#E11D48'
                                : prediction.risk_level === 'Medium'
                                  ? '#FA8617'
                                  : '#22C55E',
                          }}
                        />
                      </div>
                    </div>

                    {/* SHAP Waterfall */}
                    {shapSrc && (
                      <div className="overflow-hidden rounded-xl border border-hairline bg-track">
                        <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2">
                          <span className="text-[11px] font-semibold uppercase tracking-wider text-inkMuted">
                            SHAP Waterfall Explanation
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              onOpenLightbox(shapSrc, `SHAP Waterfall — TX #${detail.id}`)
                            }
                            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] text-inkMuted hover:bg-elevated hover:text-ink"
                          >
                            <Maximize2 className="h-3 w-3" /> Expand
                          </button>
                        </div>
                        <button
                          type="button"
                          onClick={() =>
                            onOpenLightbox(shapSrc, `SHAP Waterfall — TX #${detail.id}`)
                          }
                          className="block w-full bg-[#111113] p-2"
                        >
                          <img
                            src={shapSrc}
                            alt={`SHAP waterfall for transaction ${detail.id}`}
                            className="w-full rounded-md"
                          />
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* Quick actions */}
              <div className="grid grid-cols-2 gap-2.5 pt-1">
                <button
                  type="button"
                  onClick={() => onOpenInLab(detail.features, detail.id)}
                  className="inline-flex h-9 items-center justify-center gap-1.5 rounded-lg border border-borderStrong bg-track px-3 text-xs font-medium text-ink transition hover:border-accent-blue hover:bg-elevated"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5 text-accent-teal" />
                  Open in Risk Lab
                </button>
                <button
                  type="button"
                  onClick={() =>
                    handleCopy(JSON.stringify(detail.features, null, 2), '30-feature JSON')
                  }
                  className="inline-flex h-9 items-center justify-center gap-1.5 rounded-lg border border-borderStrong bg-track px-3 text-xs font-medium text-ink transition hover:border-accent-blue hover:bg-elevated"
                >
                  <Copy className="h-3.5 w-3.5 text-inkMuted" />
                  Copy JSON
                </button>
              </div>
            </>
          )}
        </div>
      </aside>
    </div>
  );
}
