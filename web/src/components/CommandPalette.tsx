import { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Cpu,
  LayoutDashboard,
  Search,
  ShieldAlert,
  SlidersHorizontal,
  Table2,
} from 'lucide-react';
import type { RouteId } from '../types';

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  onNavigate: (route: RouteId, opts?: { classFilter?: 'all' | 'fraud' | 'legit' }) => void;
  onJumpToTx: (txId: number) => void;
}

export function CommandPalette({ open, onClose, onNavigate, onJumpToTx }: CommandPaletteProps) {
  const [query, setQuery] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (open) {
      setQuery('');
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  const numericId = useMemo(() => {
    const cleaned = query.replace(/[#tx\s]/gi, '');
    if (/^\d+$/.test(cleaned) && cleaned.length > 0) return Number(cleaned);
    return null;
  }, [query]);

  const actions = useMemo(() => {
    const base = [
      {
        id: 'go-overview',
        label: 'Go to Overview (Home)',
        hint: 'KPI strip & triage queue',
        icon: LayoutDashboard,
        run: () => onNavigate('overview'),
      },
      {
        id: 'go-tx-all',
        label: 'Open Transactions Explorer',
        hint: 'Browse all held-out records',
        icon: Table2,
        run: () => onNavigate('transactions', { classFilter: 'all' }),
      },
      {
        id: 'go-tx-fraud',
        label: 'Filter Flagged Fraud Transactions',
        hint: 'Jump straight to Class = 1',
        icon: ShieldAlert,
        run: () => onNavigate('transactions', { classFilter: 'fraud' }),
      },
      {
        id: 'go-lab',
        label: 'Open Manual Risk Lab',
        hint: 'Score custom 30-feature payloads',
        icon: SlidersHorizontal,
        run: () => onNavigate('lab'),
      },
      {
        id: 'go-metrics',
        label: 'View Model Metrics & Thresholds',
        hint: 'Baselines & interactive threshold curve',
        icon: Activity,
        run: () => onNavigate('metrics'),
      },
      {
        id: 'go-shap',
        label: 'Open Global Explainability',
        hint: 'SHAP beeswarm, gain, force plot',
        icon: Cpu,
        run: () => onNavigate('explainability'),
      },
    ];

    const q = query.trim().toLowerCase();
    const filtered = q
      ? base.filter((a) => a.label.toLowerCase().includes(q) || a.hint.toLowerCase().includes(q))
      : base;

    if (numericId !== null) {
      return [
        {
          id: `jump-${numericId}`,
          label: `Inspect Transaction #${numericId}`,
          hint: 'Open slide-over inspector drawer',
          icon: Search,
          run: () => onJumpToTx(numericId),
        },
        ...filtered,
      ];
    }
    return filtered;
  }, [query, numericId, onNavigate, onJumpToTx]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/70 px-4 pt-[14vh] backdrop-blur-sm animate-fade-in"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label="Command palette"
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-xl border border-borderStrong bg-surface shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-3 border-b border-hairline px-4 py-3">
          <Search className="h-4 w-4 text-inkMuted" />
          <input
            ref={inputRef}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') onClose();
              if (e.key === 'Enter' && actions.length > 0) {
                actions[0].run();
                onClose();
              }
            }}
            placeholder="Jump to a page or type a transaction ID (e.g. 55527)..."
            className="w-full bg-transparent text-sm text-ink placeholder:text-inkMuted focus:outline-none"
          />
          <kbd className="rounded border border-hairline bg-track px-1.5 py-0.5 font-mono text-[10px] text-inkMuted">
            ESC
          </kbd>
        </div>

        <div className="max-h-80 overflow-y-auto p-2">
          {actions.length === 0 ? (
            <div className="px-3 py-8 text-center text-sm text-inkMuted">
              No matching commands.
            </div>
          ) : (
            actions.map((action) => {
              const Icon = action.icon;
              return (
                <button
                  key={action.id}
                  type="button"
                  onClick={() => {
                    action.run();
                    onClose();
                  }}
                  className="group flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition hover:bg-elevated focus-visible:bg-elevated focus-visible:outline-none"
                >
                  <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-md border border-hairline bg-track text-inkMuted group-hover:border-accent-blue/40 group-hover:text-[#60A5FA]">
                    <Icon className="h-4 w-4" />
                  </span>
                  <div className="min-w-0 flex-1">
                    <div className="text-sm font-medium text-ink">{action.label}</div>
                    <div className="text-xs text-inkMuted">{action.hint}</div>
                  </div>
                  <ArrowRight className="h-3.5 w-3.5 text-inkMuted opacity-0 transition group-hover:opacity-100" />
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
