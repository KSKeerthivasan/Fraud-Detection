import { X } from 'lucide-react';

interface LightboxModalProps {
  src: string | null;
  title: string;
  onClose: () => void;
}

export function LightboxModal({ src, title, onClose }: LightboxModalProps) {
  if (!src) return null;
  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/80 p-4 backdrop-blur-sm animate-fade-in"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={title}
    >
      <div
        className="relative max-h-[92vh] w-full max-w-5xl overflow-hidden rounded-xl border border-borderStrong bg-surface shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-hairline px-4 py-3">
          <h3 className="font-display text-sm font-semibold text-ink">{title}</h3>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close lightbox"
            className="flex h-8 w-8 items-center justify-center rounded-md border border-hairline bg-track text-inkMuted hover:bg-elevated hover:text-ink"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="max-h-[82vh] overflow-auto bg-[#0F1521] p-4">
          <img src={src} alt={title} className="mx-auto max-h-[76vh] w-auto rounded-lg" />
        </div>
      </div>
    </div>
  );
}
