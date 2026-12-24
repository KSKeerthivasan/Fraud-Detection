import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
} from 'lucide-react';
import type { TransactionSummary } from '../types';

interface TransactionTableProps {
  rows: TransactionSummary[];
  loading?: boolean;
  selectedId?: number | null;
  sortBy?: string;
  sortDir?: 'asc' | 'desc';
  onSort?: (col: string) => void;
  onSelectRow: (tx: TransactionSummary) => void;
  emptyMessage?: string;
  onClearFilters?: () => void;
}

export function TransactionTable({
  rows,
  loading,
  selectedId,
  sortBy,
  sortDir,
  onSort,
  onSelectRow,
  emptyMessage = 'No transactions match your filters.',
  onClearFilters,
}: TransactionTableProps) {
  const renderSortIcon = (col: string) => {
    if (!onSort) return null;
    if (sortBy !== col) return <ArrowUpDown className="h-3 w-3 opacity-40" />;
    return sortDir === 'asc' ? (
      <ArrowUp className="h-3 w-3 text-[#60A5FA]" />
    ) : (
      <ArrowDown className="h-3 w-3 text-[#60A5FA]" />
    );
  };

  const thClass = (col?: string, alignRight?: boolean) =>
    `px-3.5 py-2.5 text-[11px] font-semibold uppercase tracking-[0.06em] text-inkMuted whitespace-nowrap ${
      alignRight ? 'text-right' : 'text-left'
    } ${col && onSort ? 'cursor-pointer select-none hover:text-ink transition' : ''}`;

  const riskBarColor = (val: number) => {
    if (val >= 65) return 'bg-status-fraudBright';
    if (val >= 35) return 'bg-status-warn';
    return 'bg-status-safe';
  };

  return (
    <div className="overflow-hidden rounded-xl border border-hairline bg-surface">
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead className="sticky top-0 z-10 border-b border-hairline bg-[#141416]">
            <tr>
              <th className={thClass('id')} onClick={() => onSort?.('id')}>
                <span className="inline-flex items-center gap-1.5">TX ID {renderSortIcon('id')}</span>
              </th>
              <th className={thClass('actual_class')} onClick={() => onSort?.('actual_class')}>
                <span className="inline-flex items-center gap-1.5">
                  Status {renderSortIcon('actual_class')}
                </span>
              </th>
              <th className={thClass('hour', true)} onClick={() => onSort?.('hour')}>
                <span className="inline-flex items-center gap-1.5">Hour {renderSortIcon('hour')}</span>
              </th>
              <th className={thClass('amount', true)} onClick={() => onSort?.('amount')}>
                <span className="inline-flex items-center gap-1.5">
                  Amount {renderSortIcon('amount')}
                </span>
              </th>
              <th className={thClass('v14', true)} onClick={() => onSort?.('v14')}>
                <span className="inline-flex items-center gap-1.5">V14 {renderSortIcon('v14')}</span>
              </th>
              <th className={thClass('v17', true)} onClick={() => onSort?.('v17')}>
                <span className="inline-flex items-center gap-1.5">V17 {renderSortIcon('v17')}</span>
              </th>
              <th className={thClass('v12', true)} onClick={() => onSort?.('v12')}>
                <span className="inline-flex items-center gap-1.5">V12 {renderSortIcon('v12')}</span>
              </th>
              <th className={thClass('v4', true)} onClick={() => onSort?.('v4')}>
                <span className="inline-flex items-center gap-1.5">V4 {renderSortIcon('v4')}</span>
              </th>
              <th className="px-3.5 py-2.5 text-[11px] font-semibold uppercase tracking-[0.06em] text-inkMuted whitespace-nowrap">
                Anomaly Signal
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline">
            {loading &&
              Array.from({ length: 8 }).map((_, i) => (
                <tr key={i}>
                  <td colSpan={9} className="px-3.5 py-3">
                    <div className="skeleton h-5 w-full rounded" />
                  </td>
                </tr>
              ))}

            {!loading && rows.length === 0 && (
              <tr>
                <td colSpan={9} className="px-6 py-12 text-center">
                  <div className="text-sm text-inkMuted">{emptyMessage}</div>
                  {onClearFilters && (
                    <button
                      type="button"
                      onClick={onClearFilters}
                      className="mt-3 rounded-lg border border-borderStrong bg-track px-3.5 py-1.5 text-xs font-medium text-ink transition hover:border-accent-blue hover:bg-elevated"
                    >
                      Clear filters
                    </button>
                  )}
                </td>
              </tr>
            )}

            {!loading &&
              rows.map((row) => {
                const isFraud = row.actual_class === 1;
                const isSelected = selectedId === row.id;
                return (
                  <tr
                    key={row.id}
                    tabIndex={0}
                    onClick={() => onSelectRow(row)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onSelectRow(row);
                      }
                    }}
                    className={`cursor-pointer transition-colors focus-visible:bg-elevated focus-visible:outline-none ${
                      isSelected
                        ? 'bg-accent-blue/15'
                        : isFraud
                          ? 'bg-status-fraud/[0.08] hover:bg-status-fraud/[0.14]'
                          : 'hover:bg-elevated'
                    }`}
                  >
                    <td
                      className={`whitespace-nowrap px-3.5 py-2.5 font-mono text-xs font-medium tabular-nums text-ink ${
                        isFraud
                          ? 'border-l-[3px] border-l-status-fraudBright'
                          : isSelected
                            ? 'border-l-[3px] border-l-accent-blue'
                            : 'border-l-[3px] border-l-transparent'
                      }`}
                    >
                      #{row.id}
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-2.5">
                      {isFraud ? (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-status-fraudBright/35 bg-status-fraud/15 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-[#FDA4AF]">
                          <span className="h-1.5 w-1.5 rounded-full bg-status-fraudBright" />
                          Fraud
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5 rounded-full border border-status-safe/30 bg-status-safe/10 px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-[#4ADE80]">
                          <span className="h-1.5 w-1.5 rounded-full bg-status-safe" />
                          Legit
                        </span>
                      )}
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-2.5 text-right font-mono text-xs tabular-nums text-inkMuted">
                      {row.hour.toFixed(1)}h
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-2.5 text-right font-mono text-xs font-semibold tabular-nums text-ink">
                      ${row.amount.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}
                    </td>
                    <td
                      className={`whitespace-nowrap px-3.5 py-2.5 text-right font-mono text-xs tabular-nums ${
                        row.v14 < -2 ? 'font-semibold text-[#FDA4AF]' : 'text-inkMuted'
                      }`}
                    >
                      {row.v14.toFixed(3)}
                    </td>
                    <td
                      className={`whitespace-nowrap px-3.5 py-2.5 text-right font-mono text-xs tabular-nums ${
                        row.v17 < -2 ? 'font-semibold text-[#FDA4AF]' : 'text-inkMuted'
                      }`}
                    >
                      {row.v17.toFixed(3)}
                    </td>
                    <td
                      className={`whitespace-nowrap px-3.5 py-2.5 text-right font-mono text-xs tabular-nums ${
                        row.v12 < -2 ? 'font-semibold text-[#FDA4AF]' : 'text-inkMuted'
                      }`}
                    >
                      {row.v12.toFixed(3)}
                    </td>
                    <td
                      className={`whitespace-nowrap px-3.5 py-2.5 text-right font-mono text-xs tabular-nums ${
                        row.v4 > 2 ? 'font-semibold text-[#FDBA74]' : 'text-inkMuted'
                      }`}
                    >
                      {row.v4.toFixed(3)}
                    </td>
                    <td className="whitespace-nowrap px-3.5 py-2.5">
                      <div className="flex items-center gap-2 min-w-[110px]">
                        <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-[#232326]">
                          <div
                            className={`h-full rounded-full transition-all ${riskBarColor(row.risk_signal)}`}
                            style={{ width: `${row.risk_signal}%` }}
                          />
                        </div>
                        <span className="w-9 text-right font-mono text-[11px] tabular-nums text-inkMuted">
                          {Math.round(row.risk_signal)}%
                        </span>
                      </div>
                    </td>
                  </tr>
                );
              })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
