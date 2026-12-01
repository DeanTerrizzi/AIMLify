import { useState } from 'react';
import { BookMarked, Briefcase, ChevronDown, FlaskConical, Hourglass, Info, KeyRound, Lightbulb, Sigma, TriangleAlert, type LucideIcon } from 'lucide-react';
import type { CalloutVariant } from '@/content/types';
import { cn } from '@/lib/util';
import { Markdown } from './Markdown';

const STYLES: Record<CalloutVariant, { icon: LucideIcon; label: string; box: string; iconBox: string }> = {
  tip: { icon: Lightbulb, label: 'Tip', box: 'border-emerald-400/30 bg-emerald-500/[0.06]', iconBox: 'bg-emerald-500/15 text-emerald-600 dark:text-emerald-300' },
  note: { icon: Info, label: 'Note', box: 'border-sky-400/30 bg-sky-500/[0.06]', iconBox: 'bg-sky-500/15 text-sky-600 dark:text-sky-300' },
  warning: { icon: TriangleAlert, label: 'Watch out', box: 'border-amber-400/35 bg-amber-500/[0.07]', iconBox: 'bg-amber-500/15 text-amber-600 dark:text-amber-300' },
  key: { icon: KeyRound, label: 'Key idea', box: 'border-violet-400/35 bg-violet-500/[0.07]', iconBox: 'bg-violet-500/15 text-violet-600 dark:text-violet-300' },
  interview: { icon: Briefcase, label: 'Interview insight', box: 'border-fuchsia-400/35 bg-fuchsia-500/[0.06]', iconBox: 'bg-fuchsia-500/15 text-fuchsia-600 dark:text-fuchsia-300' },
  example: { icon: FlaskConical, label: 'Worked example', box: 'border-indigo-400/30 bg-indigo-500/[0.06]', iconBox: 'bg-indigo-500/15 text-indigo-600 dark:text-indigo-300' },
  history: { icon: Hourglass, label: 'A bit of history', box: 'border-orange-400/30 bg-orange-500/[0.06]', iconBox: 'bg-orange-500/15 text-orange-600 dark:text-orange-300' },
  formula: { icon: Sigma, label: 'Formula', box: 'border-teal-400/30 bg-teal-500/[0.06]', iconBox: 'bg-teal-500/15 text-teal-600 dark:text-teal-300' },
};

export function Callout({ variant, title, text }: { variant: CalloutVariant; title?: string; text: string }) {
  const s = STYLES[variant];
  const Icon = s.icon;
  return (
    <aside className={cn('my-6 rounded-2xl border p-4 pr-5', s.box)}>
      <div className="flex gap-3.5">
        <div className={cn('grid h-9 w-9 shrink-0 place-items-center rounded-xl', s.iconBox)}>
          <Icon className="h-5 w-5" />
        </div>
        <div className="min-w-0 flex-1 pt-0.5">
          <div className="mb-1 text-sm font-bold text-ink">{title ?? s.label}</div>
          <Markdown small>{text}</Markdown>
        </div>
      </div>
    </aside>
  );
}

export function Reveal({ title, text }: { title: string; text: string }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="my-6 overflow-hidden rounded-2xl border border-line bg-surface">
      <button type="button" onClick={() => setOpen((o) => !o)} className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left font-semibold text-ink hover:bg-surface-2">
        <span className="flex items-center gap-2.5">
          <BookMarked className="h-4.5 w-4.5 text-brand-ink" />
          {title}
        </span>
        <ChevronDown className={cn('h-5 w-5 text-muted transition-transform', open && 'rotate-180')} />
      </button>
      {open && (
        <div className="animate-rise border-t border-line px-5 py-4">
          <Markdown small>{text}</Markdown>
        </div>
      )}
    </div>
  );
}
