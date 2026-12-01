import { useEffect } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { ArrowRight, Sparkles } from 'lucide-react';
import { Icon } from '@/content/icons';
import type { ReleaseHighlights } from '@/content/releases';
import { useProgress } from '@/store/progress';
import { Button } from './ui';

/** A short "what's new" card shown once after an update: a bottom sheet on phones, a dialog elsewhere. */
export function WhatsNewCard({ release, onClose }: { release: ReleaseHighlights; onClose: () => void }) {
  const navigate = useNavigate();
  const role = useProgress((s) => s.profile.role);
  const start = release.start[role] ?? release.start.default;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose]);

  const go = (to: string) => {
    onClose();
    navigate(to);
  };

  return createPortal(
    <div className="fixed inset-0 z-50 flex items-end justify-center sm:items-center sm:p-6" role="dialog" aria-modal="true" aria-labelledby="whats-new-title">
      <div className="animate-fade absolute inset-0 bg-black/55 backdrop-blur-sm" onClick={onClose} aria-hidden="true" />
      <div
        className="animate-rise relative w-full max-w-md rounded-t-3xl border border-line bg-elevated px-6 pt-4 shadow-2xl sm:rounded-3xl sm:pt-6"
        style={{ paddingBottom: 'max(var(--safe-area-inset-bottom, env(safe-area-inset-bottom)), 24px)' }}
      >
        <div className="mx-auto mb-4 h-1.5 w-10 rounded-full bg-line-strong sm:hidden" />
        <div className="flex items-center gap-3">
          <div className="grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-brand-gradient text-white shadow-lg shadow-violet-500/25">
            <Sparkles className="h-6 w-6" />
          </div>
          <div className="min-w-0">
            <div className="text-xs font-bold tracking-[0.2em] text-brand-ink uppercase">New in {release.version}</div>
            <h2 id="whats-new-title" className="font-display text-2xl leading-tight font-bold text-ink">
              {release.name}
            </h2>
          </div>
        </div>
        <p className="mt-3 text-sm leading-relaxed text-muted">{release.summary}</p>
        <ul className="mt-4 space-y-3">
          {release.highlights.map((h) => (
            <li key={h.text} className="flex items-start gap-3">
              <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-surface-2 text-brand-ink">
                <Icon name={h.icon} className="h-[18px] w-[18px]" />
              </span>
              <span className="pt-1.5 text-sm leading-snug text-ink-soft">{h.text}</span>
            </li>
          ))}
        </ul>
        <div className="mt-6 flex gap-2">
          <Button autoFocus variant="primary" size="lg" className="flex-1" onClick={() => go(start)}>
            Show me <ArrowRight className="h-4 w-4" />
          </Button>
          <Button variant="ghost" size="lg" onClick={onClose}>
            Later
          </Button>
        </div>
        <button type="button" onClick={() => go('/whats-new')} className="mt-3 w-full rounded-lg py-1.5 text-center text-sm font-semibold text-brand-ink hover:underline">
          Full release notes
        </button>
      </div>
    </div>,
    document.body,
  );
}
