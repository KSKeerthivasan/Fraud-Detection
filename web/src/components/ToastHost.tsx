import type { ToastItem } from '../types';

export function ToastHost({ toasts }: { toasts: ToastItem[] }) {
  if (toasts.length === 0) return null;
  return (
    <div className="fixed bottom-4 right-4 z-[60] flex flex-col gap-2 pointer-events-none">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={`pointer-events-auto rounded-lg border px-3.5 py-2 text-xs font-medium shadow-xl animate-fade-in ${
            t.tone === 'error'
              ? 'border-status-fraudBright/45 bg-surface text-[#FECDD3]'
              : t.tone === 'success'
                ? 'border-status-safe/40 bg-surface text-[#BBF7D0]'
                : 'border-borderStrong bg-surface text-ink'
          }`}
        >
          {t.message}
        </div>
      ))}
    </div>
  );
}
