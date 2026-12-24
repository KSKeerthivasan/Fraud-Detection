import { useState } from 'react';
import {
  Activity,
  Cpu,
  LayoutDashboard,
  PanelLeftClose,
  PanelLeftOpen,
  Search,
  Shield,
  SlidersHorizontal,
  Table2,
  X,
} from 'lucide-react';
import type { RouteId } from '../types';

interface SidebarProps {
  activeRoute: RouteId;
  onNavigate: (route: RouteId) => void;
  onLogoClick: () => void;
  onOpenPalette: () => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  fraudCount?: number;
}

const PLATFORM_ITEMS: Array<{ id: RouteId; label: string; icon: typeof LayoutDashboard; badge?: 'fraud' }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'transactions', label: 'Transactions', icon: Table2, badge: 'fraud' },
  { id: 'lab', label: 'Risk Lab', icon: SlidersHorizontal },
];

const SYSTEM_ITEMS: Array<{ id: RouteId; label: string; icon: typeof Activity }> = [
  { id: 'metrics', label: 'Model Metrics', icon: Activity },
  { id: 'explainability', label: 'Explainability', icon: Cpu },
];

export function Sidebar({
  activeRoute,
  onNavigate,
  onLogoClick,
  onOpenPalette,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
  fraudCount,
}: SidebarProps) {
  const [showStatusCard, setShowStatusCard] = useState(true);

  const renderNavButton = (
    item: { id: RouteId; label: string; icon: typeof LayoutDashboard; badge?: 'fraud' },
    isMobile: boolean
  ) => {
    const Icon = item.icon;
    const isActive = activeRoute === item.id;
    return (
      <button
        key={item.id}
        type="button"
        onClick={() => {
          onNavigate(item.id);
          if (isMobile) onCloseMobile();
        }}
        title={collapsed && !isMobile ? item.label : undefined}
        className={`group flex w-full items-center gap-2.5 rounded-lg px-2.5 py-2 text-[13px] font-medium transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-white/30 ${
          isActive
            ? 'bg-[#1E1E22] text-[#FAFAFA] ring-1 ring-inset ring-white/[0.08]'
            : 'text-[#8B8B94] hover:bg-[#161619] hover:text-[#E4E4E7]'
        } ${collapsed && !isMobile ? 'justify-center' : ''}`}
      >
        <Icon
          className={`h-4 w-4 shrink-0 ${
            isActive ? 'text-[#FAFAFA]' : 'text-[#71717A] group-hover:text-[#D4D4D8]'
          }`}
          strokeWidth={1.75}
        />
        {(!collapsed || isMobile) && (
          <>
            <span className="truncate">{item.label}</span>
            {item.badge === 'fraud' && typeof fraudCount === 'number' && fraudCount > 0 && (
              <span className="ml-auto inline-flex items-center rounded-md bg-[#27272A] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#FCA5A5] tabular-nums">
                {fraudCount}
              </span>
            )}
          </>
        )}
      </button>
    );
  };

  const railContent = (isMobile: boolean) => (
    <div className="flex h-full flex-col bg-[#0B0B0D] border-r border-white/[0.07] select-none">
      {/* Top logo row — exact Pin 1 monochrome minimal header */}
      <div className="flex h-14 items-center justify-between px-3">
        <button
          type="button"
          onClick={() => {
            onLogoClick();
            if (isMobile) onCloseMobile();
          }}
          title="Return to Overview (Home)"
          className="group flex items-center gap-2.5 rounded-lg px-1.5 py-1 text-left transition hover:bg-[#161619] focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-white/30"
        >
          <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-[#FAFAFA] text-[#09090B]">
            <Shield className="h-4 w-4" strokeWidth={2.25} />
          </span>
          {(!collapsed || isMobile) && (
            <span className="font-display text-[14px] font-semibold tracking-tight text-[#FAFAFA]">
              Sentinel
            </span>
          )}
        </button>

        {isMobile ? (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation menu"
            className="rounded-md p-1.5 text-[#71717A] hover:bg-[#161619] hover:text-[#FAFAFA]"
          >
            <X className="h-4 w-4" />
          </button>
        ) : (
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="hidden lg:flex h-7 w-7 items-center justify-center rounded-md text-[#71717A] transition hover:bg-[#161619] hover:text-[#FAFAFA]"
          >
            {collapsed ? (
              <PanelLeftOpen className="h-4 w-4" strokeWidth={1.75} />
            ) : (
              <PanelLeftClose className="h-4 w-4" strokeWidth={1.75} />
            )}
          </button>
        )}
      </div>

      {/* Embedded sidebar search bar — exact Pin 1 pattern */}
      {(!collapsed || isMobile) && (
        <div className="px-3 pb-3">
          <button
            type="button"
            onClick={() => {
              onOpenPalette();
              if (isMobile) onCloseMobile();
            }}
            className="flex h-8 w-full items-center gap-2 rounded-md border border-white/[0.08] bg-[#111113] px-2.5 text-xs text-[#71717A] transition hover:border-white/[0.15] hover:text-[#D4D4D8]"
          >
            <Search className="h-3.5 w-3.5 shrink-0" />
            <span>Search...</span>
            <kbd className="ml-auto font-mono text-[10px] text-[#52525B]">⌘K</kbd>
          </button>
        </div>
      )}

      {/* Grouped Navigation — matches Pin 1 "Platform" & "System" */}
      <nav className="flex-1 overflow-y-auto px-2.5 py-1 space-y-5" aria-label="Primary Navigation">
        <div className="space-y-0.5">
          {(!collapsed || isMobile) && (
            <div className="px-2.5 pb-1.5 text-[11px] font-medium text-[#52525B]">
              Platform
            </div>
          )}
          {PLATFORM_ITEMS.map((item) => renderNavButton(item, isMobile))}
        </div>

        <div className="space-y-0.5">
          {(!collapsed || isMobile) && (
            <div className="px-2.5 pb-1.5 text-[11px] font-medium text-[#52525B]">
              Analytics
            </div>
          )}
          {SYSTEM_ITEMS.map((item) => renderNavButton(item, isMobile))}
        </div>
      </nav>

      {/* Bottom inset "Model Status" card — inspired directly by Pin 1 "What's new?" card */}
      {(!collapsed || isMobile) && showStatusCard && (
        <div className="px-3 pb-3">
          <div className="rounded-lg border border-white/[0.07] bg-[#111113] p-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-[#E4E4E7]">System Status</span>
              <button
                type="button"
                onClick={() => setShowStatusCard(false)}
                aria-label="Dismiss status card"
                className="text-[#52525B] hover:text-[#A1A1AA]"
              >
                <X className="h-3 w-3" />
              </button>
            </div>
            <ul className="mt-2 space-y-1.5 text-[11px] text-[#8B8B94]">
              <li className="flex items-center gap-2">
                <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" />
                XGBoost calibrated (β 0.00173)
              </li>
              <li className="flex items-center gap-2">
                <span className="h-1.5 w-1.5 rounded-full bg-[#22C55E]" />
                TreeSHAP explainer ready
              </li>
              <li className="flex items-center gap-2">
                <span className="h-1.5 w-1.5 rounded-full bg-[#52525B]" />
                FastAPI v1.1 connected
              </li>
            </ul>
          </div>
        </div>
      )}

      {/* Subtle profile/workspace footer */}
      {(!collapsed || isMobile) && (
        <div className="border-t border-white/[0.07] px-3 py-2.5 flex items-center gap-2.5">
          <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-[#1C1C1F] border border-white/[0.1] font-mono text-[10px] font-semibold text-[#E4E4E7]">
            FD
          </div>
          <div className="min-w-0 leading-tight">
            <div className="truncate text-xs font-medium text-[#E4E4E7]">Fraud Ops</div>
            <div className="truncate text-[10px] text-[#71717A]">Kaggle Credit Card Split</div>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <>
      <aside
        className={`hidden lg:block shrink-0 transition-[width] duration-200 ease-out ${
          collapsed ? 'w-[64px]' : 'w-[228px]'
        }`}
      >
        {railContent(false)}
      </aside>

      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden animate-fade-in">
          <div className="fixed inset-0 bg-black/70 backdrop-blur-sm" onClick={onCloseMobile} />
          <div className="relative z-10 h-full w-[248px] shadow-2xl">{railContent(true)}</div>
        </div>
      )}
    </>
  );
}
