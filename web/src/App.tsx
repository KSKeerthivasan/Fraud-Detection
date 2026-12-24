import { useCallback, useEffect, useRef, useState } from 'react';
import { api } from './api';
import { CommandPalette } from './components/CommandPalette';
import { InspectorDrawer } from './components/InspectorDrawer';
import { LightboxModal } from './components/LightboxModal';
import { Sidebar } from './components/Sidebar';
import { ToastHost } from './components/ToastHost';
import { Topbar } from './components/Topbar';
import { ExplainabilityPage } from './pages/ExplainabilityPage';
import { MetricsPage } from './pages/MetricsPage';
import { OverviewPage } from './pages/OverviewPage';
import { RiskLabPage } from './pages/RiskLabPage';
import { TransactionsPage } from './pages/TransactionsPage';
import type {
  MetricsResponse,
  OverviewResponse,
  RouteId,
  ToastItem,
  TransactionSummary,
} from './types';

export function App() {
  const [route, setRoute] = useState<RouteId>('overview');
  const [txFilterPreset, setTxFilterPreset] = useState<'all' | 'fraud' | 'legit'>('all');
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return localStorage.getItem('sentinel.rail.collapsed') === 'true';
    } catch {
      return false;
    }
  });
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [paletteOpen, setPaletteOpen] = useState(false);

  const [apiOnline, setApiOnline] = useState<boolean | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [metrics, setMetrics] = useState<MetricsResponse | null>(null);
  const [loadingCore, setLoadingCore] = useState(true);

  const [selectedTxId, setSelectedTxId] = useState<number | null>(null);
  const [visibleRows, setVisibleRows] = useState<TransactionSummary[]>([]);
  const [labPrefill, setLabPrefill] = useState<{ features: Record<string, number>; txId?: number } | null>(null);

  const [lightbox, setLightbox] = useState<{ src: string | null; title: string }>({
    src: null,
    title: '',
  });
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const toastCounter = useRef(0);
  const mainScrollRef = useRef<HTMLElement>(null);

  useEffect(() => {
    mainScrollRef.current?.scrollTo({ top: 0, behavior: 'auto' });
  }, [route]);

  const pushToast = useCallback((message: string, tone: 'info' | 'success' | 'error' = 'info') => {
    const id = ++toastCounter.current;
    setToasts((prev) => [...prev, { id, message, tone }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 2800);
  }, []);

  const loadCore = useCallback(() => {
    setLoadingCore(true);
    api
      .health()
      .then((h) => {
        setApiOnline(h.status === 'ok' && h.model_loaded);
        return Promise.all([api.overview(), api.metrics()]);
      })
      .then(([ov, met]) => {
        setOverview(ov);
        setMetrics(met);
        if (ov.preview_transactions.length > 0 && visibleRows.length === 0) {
          setVisibleRows(ov.preview_transactions);
        }
      })
      .catch(() => {
        setApiOnline(false);
      })
      .finally(() => setLoadingCore(false));
  }, [visibleRows.length]);

  useEffect(() => {
    loadCore();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem('sentinel.rail.collapsed', String(sidebarCollapsed));
    } catch {
      // ignore storage errors
    }
  }, [sidebarCollapsed]);

  const handleNavigate = useCallback(
    (next: RouteId, opts?: { classFilter?: 'all' | 'fraud' | 'legit' }) => {
      setRoute(next);
      if (opts?.classFilter) setTxFilterPreset(opts.classFilter);
    },
    []
  );

  // Clicking logo redirects cleanly to Overview (Home) & resets active drawer
  const handleLogoClick = useCallback(() => {
    setRoute('overview');
    setTxFilterPreset('all');
    setSelectedTxId(null);
    setPaletteOpen(false);
    setLightbox({ src: null, title: '' });
  }, []);

  const currentIdx = selectedTxId !== null ? visibleRows.findIndex((r) => r.id === selectedTxId) : -1;
  const hasPrev = currentIdx > 0;
  const hasNext = currentIdx >= 0 && currentIdx < visibleRows.length - 1;

  const stepPrev = useCallback(() => {
    if (currentIdx > 0) setSelectedTxId(visibleRows[currentIdx - 1].id);
  }, [currentIdx, visibleRows]);

  const stepNext = useCallback(() => {
    if (currentIdx >= 0 && currentIdx < visibleRows.length - 1) {
      setSelectedTxId(visibleRows[currentIdx + 1].id);
    }
  }, [currentIdx, visibleRows]);

  // Global keyboard shortcuts: Cmd+K, Esc, J/K stepping inside drawer
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
        e.preventDefault();
        setPaletteOpen((open) => !open);
        return;
      }
      if (e.key === 'Escape') {
        if (lightbox.src) {
          setLightbox({ src: null, title: '' });
        } else if (paletteOpen) {
          setPaletteOpen(false);
        } else if (selectedTxId !== null) {
          setSelectedTxId(null);
        }
        return;
      }
      const tag = (e.target as HTMLElement)?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
      if (selectedTxId !== null && !paletteOpen && !lightbox.src) {
        if (e.key.toLowerCase() === 'j' || e.key === 'ArrowDown') {
          e.preventDefault();
          stepNext();
        } else if (e.key.toLowerCase() === 'k' || e.key === 'ArrowUp') {
          e.preventDefault();
          stepPrev();
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [lightbox.src, paletteOpen, selectedTxId, stepNext, stepPrev]);

  const handleSelectTx = useCallback((tx: TransactionSummary) => {
    setSelectedTxId(tx.id);
  }, []);

  const handleOpenInLab = useCallback(
    (features: Record<string, number>, txId: number) => {
      setLabPrefill({ features, txId });
      setSelectedTxId(null);
      setRoute('lab');
      pushToast(`Loaded TX #${txId} into Risk Lab`, 'info');
    },
    [pushToast]
  );

  return (
    <div className="flex h-screen overflow-hidden bg-canvas text-ink">
      <Sidebar
        activeRoute={route}
        onNavigate={handleNavigate}
        onLogoClick={handleLogoClick}
        onOpenPalette={() => setPaletteOpen(true)}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        fraudCount={overview?.dataset.fraud}
      />

      <div className="flex min-w-0 flex-1 flex-col overflow-hidden">
        <Topbar
          route={route}
          onOpenMobile={() => setMobileMenuOpen(true)}
          onOpenPalette={() => setPaletteOpen(true)}
          onLogoClick={handleLogoClick}
          apiOnline={apiOnline}
          onRetryHealth={loadCore}
        />

        <main ref={mainScrollRef} className="flex-1 overflow-y-auto px-4 py-5 lg:px-6">
          <div className="mx-auto max-w-[1440px]">
            {apiOnline === false && (
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-status-fraudBright/40 bg-status-fraud/15 px-4 py-3 text-sm text-[#FECDD3]">
                <span>
                  Cannot reach FastAPI backend on <code className="font-mono">localhost:8000</code>. Ensure the API server is running.
                </span>
                <button
                  type="button"
                  onClick={loadCore}
                  className="rounded-lg border border-status-fraudBright/50 bg-surface px-3 py-1.5 text-xs font-semibold text-ink hover:bg-elevated"
                >
                  Retry Connection
                </button>
              </div>
            )}

            {route === 'overview' && (
              <OverviewPage
                overview={overview}
                metrics={metrics}
                loading={loadingCore}
                selectedTxId={selectedTxId}
                onSelectTx={(tx) => {
                  if (overview?.preview_transactions) setVisibleRows(overview.preview_transactions);
                  handleSelectTx(tx);
                }}
                onNavigate={handleNavigate}
              />
            )}

            {route === 'transactions' && (
              <TransactionsPage
                initialClassFilter={txFilterPreset}
                selectedTxId={selectedTxId}
                onSelectTx={handleSelectTx}
                onRowsLoaded={setVisibleRows}
                onToast={pushToast}
              />
            )}

            {route === 'lab' && (
              <RiskLabPage
                prefill={labPrefill}
                onOpenLightbox={(src, title) => setLightbox({ src, title })}
                onToast={pushToast}
              />
            )}

            {route === 'metrics' && (
              <MetricsPage
                metrics={metrics}
                loading={loadingCore}
                onOpenLightbox={(src, title) => setLightbox({ src, title })}
              />
            )}

            {route === 'explainability' && (
              <ExplainabilityPage
                onOpenLightbox={(src, title) => setLightbox({ src, title })}
              />
            )}
          </div>
        </main>
      </div>

      {/* Slide-over Right Inspector Drawer */}
      <InspectorDrawer
        txId={selectedTxId}
        onClose={() => setSelectedTxId(null)}
        onPrev={currentIdx >= 0 ? stepPrev : undefined}
        onNext={currentIdx >= 0 ? stepNext : undefined}
        hasPrev={hasPrev}
        hasNext={hasNext}
        onOpenInLab={handleOpenInLab}
        onOpenLightbox={(src, title) => setLightbox({ src, title })}
        onToast={pushToast}
      />

      {/* Cmd+K Command Palette */}
      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={handleNavigate}
        onJumpToTx={(txId) => {
          setRoute('transactions');
          setSelectedTxId(txId);
        }}
      />

      {/* Image / SHAP Lightbox Modal */}
      <LightboxModal
        src={lightbox.src}
        title={lightbox.title}
        onClose={() => setLightbox({ src: null, title: '' })}
      />

      {/* Toast Notifications */}
      <ToastHost toasts={toasts} />
    </div>
  );
}

export default App;
