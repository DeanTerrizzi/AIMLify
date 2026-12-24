import { Flame, Sparkles, Target, TriangleAlert, X, Zap } from 'lucide-react';
import { cn } from '@/lib/util';
import { useUI, type Toast } from '@/store/ui';

function ToastIcon({ t }: { t: Toast }) {
  if (t.kind === 'achievement') return <span className="text-2xl leading-none">{t.icon ?? '🏆'}</span>;
  const map = { xp: Zap, goal: Target, info: Sparkles, error: TriangleAlert, streak: Flame } as const;
  const Cmp = map[t.kind as keyof typeof map] ?? Sparkles;
  return <Cmp className="h-5 w-5" />;
}

export function Toasts() {
  const toasts = useUI((s) => s.toasts);
  const dismiss = useUI((s) => s.dismissToast);
  return (
    <div className="pointer-events-none fixed right-5 bottom-5 z-[60] flex w-80 flex-col gap-2">
      {toasts.map((t) => (
        <div
          key={t.id}
          className={cn(
            'animate-rise pointer-events-auto flex items-start gap-3 rounded-2xl border p-3.5 shadow-xl backdrop-blur-xl',
            t.kind === 'achievement' ? 'border-amber-300/50 bg-gradient-to-br from-amber-100/95 to-orange-100/95 dark:from-amber-500/25 dark:to-fuchsia-500/20 dark:bg-elevated/90' : 'border-line bg-elevated/95',
          )}
        >
          <div
            className={cn(
              'grid h-9 w-9 shrink-0 place-items-center rounded-xl',
              t.kind === 'xp' && 'bg-brand/15 text-brand-ink',
              t.kind === 'goal' && 'bg-emerald-500/15 text-good-ink',
              t.kind === 'streak' && 'bg-orange-500/15 text-orange-500',
              t.kind === 'error' && 'bg-rose-500/15 text-bad-ink',
              t.kind === 'info' && 'bg-sky-500/15 text-sky-500',
              t.kind === 'achievement' && 'bg-white/60 dark:bg-white/10',
            )}
          >
            <ToastIcon t={t} />
          </div>
          <div className="min-w-0 flex-1">
            {t.kind === 'achievement' && <div className="text-[10px] font-bold tracking-widest text-amber-700 uppercase dark:text-amber-300">Achievement unlocked</div>}
            <div className="text-sm font-bold text-ink">{t.title}</div>
            {t.body && <div className={cn('text-xs text-muted', t.kind === 'info' || t.kind === 'error' ? 'line-clamp-4' : 'truncate')}>{t.body}</div>}
          </div>
          <button type="button" className="text-faint hover:text-ink" onClick={() => dismiss(t.id)} aria-label="Dismiss">
            <X className="h-4 w-4" />
          </button>
        </div>
      ))}
    </div>
  );
}
