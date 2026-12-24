import { Menu, RefreshCw, Search } from 'lucide-react';
import type { RouteId } from '../types';

interface TopbarProps {
  route: RouteId;
  onOpenMobile: () => void;
  onOpenPalette: () => void;
  onLogoClick: () => void;
  apiOnline: boolean | null;
  onRetryHealth: () => void;
}

const ROUTE_TITLES: Record<RouteId, { title: string; section: string }> = {
  overview: { title: 'Overview', section: 'Risk Command' },
  transactions: { title: 'Transactions Explorer', section: 'Audit Queue' },
  lab: { title: 'Manual Risk Lab', section: 'Inference Studio' },
  metrics: { title: 'Model Metrics', section: 'Calibration & Curves' },
  explainability: { title: 'Global Explainability', section: 'SHAP Attribution' },
};

export function Topbar({
  route,
  onOpenMobile,
  onOpenPalette,
  onLogoClick,
  apiOnline,
  onRetryHealth,
}: TopbarProps) {
  const meta = ROUTE_TITLES[route];

  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between gap-3 border-b border-white/[0.07] bg-[#0B0B0D]/95 px-4 backdrop-blur lg:px-6">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobile}
          aria-label="Open navigation menu"
          className="flex h-9 w-9 items-center justify-center rounded-lg border border-hairline bg-track text-inkMuted hover:bg-elevated hover:text-ink lg:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div className="flex items-center gap-2 min-w-0 text-sm">
          <button
            type="button"
            onClick={onLogoClick}
            className="hidden sm:inline text-inkMuted transition hover:text-ink"
          >
            Sentinel
          </button>
          <span className="hidden sm:inline text-borderStrong">/</span>
          <span className="truncate font-display font-semibold text-ink">{meta.title}</span>
          <span className="hidden md:inline-flex items-center rounded-md border border-hairline bg-track px-2 py-0.5 font-mono text-[10px] uppercase tracking-wider text-inkMuted">
            {meta.section}
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2.5">
        <button
          type="button"
          onClick={onOpenPalette}
          className="flex h-8 items-center gap-2 rounded-md border border-white/[0.08] bg-[#111113] px-3 text-xs text-[#8B8B94] transition hover:border-white/[0.16] hover:text-[#FAFAFA] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-white/30"
        >
          <Search className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Search TX or jump...</span>
          <kbd className="hidden md:inline rounded border border-hairline bg-surface px-1.5 py-0.5 font-mono text-[10px] text-inkMuted">
            ⌘K
          </kbd>
        </button>

        {apiOnline === true && (
          <div className="inline-flex h-8 items-center gap-2 rounded-full border border-[#22C55E]/25 bg-[#22C55E]/10 px-2.5 text-[11px] font-medium text-[#4ADE80]">
            <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" />
            <span className="hidden sm:inline">API Live</span>
          </div>
        )}
        {apiOnline === false && (
          <button
            type="button"
            onClick={onRetryHealth}
            className="inline-flex h-9 items-center gap-1.5 rounded-full border border-status-fraudBright/40 bg-status-fraud/15 px-3 text-xs font-medium text-[#FDA4AF] transition hover:bg-status-fraud/25"
          >
            <RefreshCw className="h-3 w-3" />
            <span>Retry API</span>
          </button>
        )}
        {apiOnline === null && (
          <div className="inline-flex h-9 items-center gap-2 rounded-full border border-hairline bg-track px-3 text-xs text-inkMuted">
            <span className="h-2 w-2 rounded-full bg-status-warn animate-pulse" />
            <span className="hidden sm:inline">Connecting</span>
          </div>
        )}
      </div>
    </header>
  );
}
