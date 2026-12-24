import { useEffect, useState } from 'react';
import { api } from '../api';
import type { ExplainabilityChartsResponse } from '../types';

interface ExplainabilityPageProps {
  onOpenLightbox?: (src: string, title: string) => void;
}

export function ExplainabilityPage(_props: ExplainabilityPageProps) {
  const [data, setData] = useState<ExplainabilityChartsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    api
      .explainabilityCharts()
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const maxAbsSample = data
    ? Math.max(0.01, ...data.sample_fraud.contributions.map((c) => Math.abs(c.shap)))
    : 1;

  return (
    <div className="space-y-5 animate-fade-in">
      {error && (
        <div className="rounded-xl border border-[#EF4444]/35 bg-[#EF4444]/10 px-4 py-3 text-xs text-[#FCA5A5]">
          Failed to load explainability data: {error} (ensure FastAPI is restarted on port 8000).
        </div>
      )}

      {/* Top 2-col: Global Mean |SHAP| + XGBoost Gain (pin/285204588900493137 + pin/285204588900185963) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Global SHAP Importance */}
        <div className="rounded-xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-4 flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-ink">
                Global Feature Impact (Mean |SHAP|)
              </h2>
              <p className="text-xs text-inkMuted">
                Average attribution magnitude across {data?.sample_count ?? '—'} stratified test transactions
              </p>
            </div>
            <span className="rounded-md border border-white/10 bg-[#1C1C1F] px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-inkMuted">
              Top 12
            </span>
          </div>

          {!data ? (
            <div className="space-y-3">
              {Array.from({ length: 8 }).map((_, i) => (
                <div key={i} className="skeleton h-6 w-full rounded" />
              ))}
            </div>
          ) : (
            <div className="space-y-3">
              {data.global_shap.map((item) => {
                const pushesFraud = item.fraud_direction >= 0;
                return (
                  <div key={item.feature} className="group">
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <div className="flex items-center gap-2">
                        <span className="w-12 font-mono font-medium text-ink">{item.feature}</span>
                        <span
                          className={`rounded-full px-1.5 py-0.2 text-[9px] font-semibold uppercase ${
                            pushesFraud
                              ? 'bg-[#EF4444]/10 text-[#FCA5A5]'
                              : 'bg-[#22C55E]/10 text-[#4ADE80]'
                          }`}
                        >
                          {pushesFraud ? '+Fraud' : '−Legit'}
                        </span>
                      </div>
                      <span className="font-mono tabular-nums text-[#A1A1AA]">
                        {item.mean_abs.toFixed(4)}
                      </span>
                    </div>
                    <div className="h-[7px] w-full overflow-hidden rounded-full bg-white/[0.05]">
                      <div
                        className="h-full rounded-full bg-[#FAFAFA] transition-all duration-300 group-hover:bg-[#E4E4E7]"
                        style={{ width: `${Math.max(3, item.normalized)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* XGBoost Gain Importance */}
        <div className="rounded-xl border border-white/[0.07] bg-surface p-5">
          <div className="mb-4 flex items-start justify-between gap-2">
            <div>
              <h2 className="font-display text-sm font-semibold text-ink">
                XGBoost Feature Importance (Gain)
              </h2>
              <p className="text-xs text-inkMuted">
                Average split gain contributed by each feature across boosted trees
              </p>
            </div>
            <span className="rounded-md border border-white/10 bg-[#1C1C1F] px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-inkMuted">
              Top 12
            </span>
          </div>

          {!data ? (
            <div className="space-y-3">
              {Array.from({ length: 8 }).map((_, i) => (
                <div key={i} className="skeleton h-6 w-full rounded" />
              ))}
            </div>
          ) : (
            <div className="space-y-3">
              {data.gain_importance.map((item) => (
                <div key={item.feature} className="group">
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <span className="font-mono font-medium text-ink">{item.feature}</span>
                    <span className="font-mono tabular-nums text-[#A1A1AA]">
                      {item.gain.toFixed(1)}
                    </span>
                  </div>
                  <div className="h-[7px] w-full overflow-hidden rounded-full bg-white/[0.05]">
                    <div
                      className="h-full rounded-full bg-[#A1A1AA] transition-all duration-300 group-hover:bg-[#FAFAFA]"
                      style={{ width: `${Math.max(3, item.normalized)}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Diverging SHAP Attribution Waterfall — Sample Fraud (pin/336995984604467840) */}
      <div className="rounded-xl border border-white/[0.07] bg-surface p-5">
        <div className="mb-4 flex flex-wrap items-start justify-between gap-3 border-b border-white/[0.07] pb-4">
          <div>
            <h2 className="font-display text-sm font-semibold text-ink">
              Diverging SHAP Attribution — Sample Fraud{' '}
              {data && (
                <span className="ml-1 font-mono text-[#FCA5A5]">TX #{data.sample_fraud.tx_id}</span>
              )}
            </h2>
            <p className="text-xs text-inkMuted">
              Coral bars push log-odds toward <strong className="text-[#FCA5A5]">Fraud (+)</strong>; emerald bars push toward <strong className="text-[#4ADE80]">Legitimate (−)</strong>.
            </p>
          </div>
          {data && (
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs tabular-nums">
              <span className="rounded-md border border-white/10 bg-[#1C1C1F] px-2.5 py-1 text-[#A1A1AA]">
                Amount: <strong className="text-ink">${data.sample_fraud.amount.toFixed(2)}</strong>
              </span>
              <span className="rounded-md border border-white/10 bg-[#1C1C1F] px-2.5 py-1 text-[#A1A1AA]">
                Base: <strong className="text-ink">{data.sample_fraud.base_value.toFixed(3)}</strong>
              </span>
              <span className="rounded-md border border-[#EF4444]/30 bg-[#EF4444]/10 px-2.5 py-1 text-[#FCA5A5]">
                Output f(x): <strong>{data.sample_fraud.final_value.toFixed(3)}</strong>
              </span>
            </div>
          )}
        </div>

        {!data ? (
          <div className="space-y-3">
            {Array.from({ length: 8 }).map((_, i) => (
              <div key={i} className="skeleton h-7 w-full rounded" />
            ))}
          </div>
        ) : (
          <div className="divide-y divide-white/[0.05]">
            {data.sample_fraud.contributions.map((c) => {
              const isPos = c.shap >= 0;
              const widthPct = Math.min(100, (Math.abs(c.shap) / maxAbsSample) * 100);
              return (
                <div
                  key={c.feature}
                  className="grid grid-cols-[110px_1fr_80px] items-center gap-3 py-2.5 transition hover:bg-white/[0.02] sm:grid-cols-[140px_1fr_92px]"
                >
                  <div className="min-w-0">
                    <span className="font-mono text-xs font-semibold text-ink">{c.feature}</span>
                    <span className="ml-1.5 font-mono text-[10px] tabular-nums text-[#71717A]">
                      ({c.raw_value})
                    </span>
                  </div>

                  {/* Diverging bar track centered at 50% */}
                  <div className="relative flex h-5 items-center">
                    <div className="absolute left-1/2 top-0 bottom-0 w-px bg-white/15" />
                    <div className="flex w-1/2 justify-end pr-1">
                      {!isPos && (
                        <div
                          className="h-2.5 rounded-l-full bg-[#22C55E] transition-all"
                          style={{ width: `${Math.max(3, widthPct)}%` }}
                        />
                      )}
                    </div>
                    <div className="flex w-1/2 justify-start pl-1">
                      {isPos && (
                        <div
                          className="h-2.5 rounded-r-full bg-[#EF4444] transition-all"
                          style={{ width: `${Math.max(3, widthPct)}%` }}
                        />
                      )}
                    </div>
                  </div>

                  <div
                    className={`text-right font-mono text-xs font-medium tabular-nums ${
                      isPos ? 'text-[#FCA5A5]' : 'text-[#4ADE80]'
                    }`}
                  >
                    {isPos ? '+' : ''}
                    {c.shap.toFixed(4)}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
