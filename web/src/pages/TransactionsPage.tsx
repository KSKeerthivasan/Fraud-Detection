import { useCallback, useEffect, useState } from 'react';
import { ChevronLeft, ChevronRight, Download, Search, X } from 'lucide-react';
import { api } from '../api';
import { TransactionTable } from '../components/TransactionTable';
import type { TransactionSummary, TransactionsResponse } from '../types';

interface TransactionsPageProps {
  initialClassFilter?: 'all' | 'fraud' | 'legit';
  selectedTxId: number | null;
  onSelectTx: (tx: TransactionSummary) => void;
  onRowsLoaded: (rows: TransactionSummary[]) => void;
  onToast: (message: string, tone?: 'info' | 'success' | 'error') => void;
}

export function TransactionsPage({
  initialClassFilter = 'all',
  selectedTxId,
  onSelectTx,
  onRowsLoaded,
  onToast,
}: TransactionsPageProps) {
  const [classFilter, setClassFilter] = useState<'all' | 'fraud' | 'legit'>(initialClassFilter);
  const [search, setSearch] = useState('');
  const [debouncedSearch, setDebouncedSearch] = useState('');
  const [minAmount, setMinAmount] = useState('');
  const [maxAmount, setMaxAmount] = useState('');
  const [sortBy, setSortBy] = useState('id');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('asc');
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const [data, setData] = useState<TransactionsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setClassFilter(initialClassFilter);
    setPage(1);
  }, [initialClassFilter]);

  useEffect(() => {
    const t = setTimeout(() => {
      setDebouncedSearch(search);
      setPage(1);
    }, 220);
    return () => clearTimeout(t);
  }, [search]);

  const load = useCallback(() => {
    setLoading(true);
    setError(null);
    api
      .transactions({
        search: debouncedSearch,
        class_filter: classFilter,
        min_amount: minAmount,
        max_amount: maxAmount,
        sort_by: sortBy,
        sort_dir: sortDir,
        page,
        page_size: pageSize,
      })
      .then((res) => {
        setData(res);
        onRowsLoaded(res.items);
      })
      .catch((err: Error) => {
        setError(err.message);
      })
      .finally(() => setLoading(false));
  }, [debouncedSearch, classFilter, minAmount, maxAmount, sortBy, sortDir, page, pageSize, onRowsLoaded]);

  useEffect(() => {
    load();
  }, [load]);

  const handleSort = (col: string) => {
    if (sortBy === col) {
      setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    } else {
      setSortBy(col);
      setSortDir(col === 'amount' || col === 'actual_class' ? 'desc' : 'asc');
    }
    setPage(1);
  };

  const clearFilters = () => {
    setSearch('');
    setDebouncedSearch('');
    setMinAmount('');
    setMaxAmount('');
    setClassFilter('all');
    setSortBy('id');
    setSortDir('asc');
    setPage(1);
  };

  const exportCsv = () => {
    if (!data || data.items.length === 0) return;
    const headers = ['id', 'actual_class', 'hour', 'amount', 'v14', 'v17', 'v12', 'v4', 'risk_signal'];
    const lines = [
      headers.join(','),
      ...data.items.map((r) => headers.map((h) => r[h as keyof TransactionSummary]).join(',')),
    ];
    const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `sentinel-transactions-page-${data.page}.csv`;
    a.click();
    URL.revokeObjectURL(url);
    onToast(`Exported ${data.items.length} rows to CSV`, 'success');
  };

  const startRow = data && data.total > 0 ? (data.page - 1) * data.page_size + 1 : 0;
  const endRow = data ? Math.min(data.total, data.page * data.page_size) : 0;

  return (
    <div className="space-y-4 animate-fade-in">
      {/* Filter & View Toolbar */}
      <div className="rounded-xl border border-hairline bg-surface p-3.5">
        <div className="flex flex-col gap-3 xl:flex-row xl:items-center xl:justify-between">
          {/* Segmented Class Pills */}
          <div className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-hairline bg-track p-1">
            {(
              [
                { id: 'all', label: 'All Records', count: data?.counts.all },
                { id: 'fraud', label: 'Flagged Fraud', count: data?.counts.fraud },
                { id: 'legit', label: 'Legitimate', count: data?.counts.legit },
              ] as const
            ).map((opt) => {
              const active = classFilter === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => {
                    setClassFilter(opt.id);
                    setPage(1);
                  }}
                  className={`inline-flex items-center gap-2 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? opt.id === 'fraud'
                        ? 'bg-status-fraud/20 text-[#FECDD3] border border-status-fraudBright/35'
                        : 'bg-elevated text-ink border border-borderStrong'
                      : 'border border-transparent text-inkMuted hover:text-ink'
                  }`}
                >
                  {opt.id === 'fraud' && (
                    <span className="h-1.5 w-1.5 rounded-full bg-status-fraudBright" />
                  )}
                  {opt.id === 'legit' && (
                    <span className="h-1.5 w-1.5 rounded-full bg-status-safe" />
                  )}
                  {opt.label}
                  {typeof opt.count === 'number' && (
                    <span className="font-mono text-[10px] tabular-nums opacity-80">
                      {opt.count.toLocaleString()}
                    </span>
                  )}
                </button>
              );
            })}
          </div>

          {/* Search + Amount Filters + Export */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[200px] flex-1 sm:flex-none">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-inkMuted" />
              <input
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Search TX ID or amount..."
                className="h-9 w-full rounded-lg border border-borderStrong bg-track pl-8 pr-7 text-xs text-ink placeholder:text-inkMuted focus:border-accent-blue focus:outline-none"
              />
              {search && (
                <button
                  type="button"
                  onClick={() => setSearch('')}
                  aria-label="Clear search"
                  className="absolute right-2 top-1/2 -translate-y-1/2 text-inkMuted hover:text-ink"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              )}
            </div>

            <input
              type="number"
              value={minAmount}
              onChange={(e) => {
                setMinAmount(e.target.value);
                setPage(1);
              }}
              placeholder="Min $"
              className="h-9 w-20 rounded-lg border border-borderStrong bg-track px-2.5 font-mono text-xs tabular-nums text-ink placeholder:text-inkMuted focus:border-accent-blue focus:outline-none"
            />
            <input
              type="number"
              value={maxAmount}
              onChange={(e) => {
                setMaxAmount(e.target.value);
                setPage(1);
              }}
              placeholder="Max $"
              className="h-9 w-20 rounded-lg border border-borderStrong bg-track px-2.5 font-mono text-xs tabular-nums text-ink placeholder:text-inkMuted focus:border-accent-blue focus:outline-none"
            />

            <select
              value={pageSize}
              onChange={(e) => {
                setPageSize(Number(e.target.value));
                setPage(1);
              }}
              aria-label="Rows per page"
              className="h-9 rounded-lg border border-borderStrong bg-track px-2.5 text-xs text-ink focus:border-accent-blue focus:outline-none"
            >
              {[10, 20, 40, 100].map((n) => (
                <option key={n} value={n}>
                  {n} / page
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={exportCsv}
              className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-borderStrong bg-track px-3 text-xs font-medium text-ink transition hover:border-accent-blue hover:bg-elevated"
            >
              <Download className="h-3.5 w-3.5 text-accent-teal" />
              CSV
            </button>
          </div>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-status-fraudBright/40 bg-status-fraud/10 px-4 py-3 text-xs text-[#FECDD3]">
          Failed to load transactions: {error}
        </div>
      )}

      {/* Clickable HTML Table */}
      <TransactionTable
        rows={data?.items ?? []}
        loading={loading}
        selectedId={selectedTxId}
        sortBy={sortBy}
        sortDir={sortDir}
        onSort={handleSort}
        onSelectRow={onSelectTx}
        onClearFilters={clearFilters}
      />

      {/* Pagination Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-hairline bg-surface px-4 py-2.5 text-xs text-inkMuted">
        <div className="flex items-center gap-3">
          <span>
            Showing{' '}
            <strong className="font-mono tabular-nums text-ink">
              {startRow}–{endRow}
            </strong>{' '}
            of{' '}
            <strong className="font-mono tabular-nums text-ink">
              {data ? data.total.toLocaleString() : '—'}
            </strong>
          </span>
          <span className="hidden sm:inline text-borderStrong">|</span>
          <span className="hidden sm:inline">
            Tip: Click any row, then press <kbd className="rounded border border-hairline bg-track px-1 font-mono text-[10px] text-ink">J</kbd> / <kbd className="rounded border border-hairline bg-track px-1 font-mono text-[10px] text-ink">K</kbd> to step
          </span>
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={!data || data.page <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            className="inline-flex h-8 items-center gap-1 rounded-md border border-borderStrong bg-track px-2.5 text-xs text-ink hover:bg-elevated disabled:opacity-35"
          >
            <ChevronLeft className="h-3.5 w-3.5" /> Prev
          </button>
          <span className="px-2 font-mono tabular-nums text-ink">
            {data?.page ?? 1} / {data?.total_pages ?? 1}
          </span>
          <button
            type="button"
            disabled={!data || data.page >= data.total_pages}
            onClick={() => setPage((p) => p + 1)}
            className="inline-flex h-8 items-center gap-1 rounded-md border border-borderStrong bg-track px-2.5 text-xs text-ink hover:bg-elevated disabled:opacity-35"
          >
            Next <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
