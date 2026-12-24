import { useEffect, useId, type ButtonHTMLAttributes, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Sparkles, X } from 'lucide-react';
import { cn } from '@/lib/util';

/* --------------------------------- Button --------------------------------- */

type Variant = 'primary' | 'secondary' | 'ghost' | 'outline' | 'success' | 'danger';
type Size = 'sm' | 'md' | 'lg';

const VARIANTS: Record<Variant, string> = {
  primary: 'bg-brand-gradient text-white shadow-lg shadow-brand/25 hover:brightness-110 hover:shadow-brand/40',
  secondary: 'bg-surface-2 text-ink border border-line hover:border-line-strong hover:bg-surface',
  ghost: 'text-muted hover:text-ink hover:bg-surface-2',
  outline: 'border border-line-strong text-ink hover:bg-surface-2',
  success: 'bg-emerald-500 text-white shadow-lg shadow-emerald-500/25 hover:brightness-110',
  danger: 'bg-rose-500 text-white shadow-lg shadow-rose-500/25 hover:brightness-110',
};
const SIZES: Record<Size, string> = {
  sm: 'h-8 px-3 text-sm gap-1.5 rounded-xl',
  md: 'h-10 px-4 text-sm gap-2 rounded-xl',
  lg: 'h-12 px-6 text-base gap-2.5 rounded-2xl',
};

export function Button({
  variant = 'secondary',
  size = 'md',
  className,
  children,
  ...rest
}: ButtonHTMLAttributes<HTMLButtonElement> & { variant?: Variant; size?: Size }) {
  return (
    <button
      type="button"
      className={cn(
        'inline-flex shrink-0 select-none items-center justify-center font-semibold transition-all duration-150 active:scale-[0.97] disabled:pointer-events-none disabled:opacity-45',
        VARIANTS[variant],
        SIZES[size],
        className,
      )}
      {...rest}
    >
      {children}
    </button>
  );
}

/* ---------------------------------- Card ---------------------------------- */

export function Card({ className, children, hover, ...rest }: React.HTMLAttributes<HTMLDivElement> & { hover?: boolean }) {
  return (
    <div className={cn('card', hover && 'transition-all duration-200 hover:-translate-y-0.5 hover:border-line-strong', className)} {...rest}>
      {children}
    </div>
  );
}

/* ---------------------------------- Badge --------------------------------- */

/** Marks content from the newest release until the learner has used it. */
export function NewBadge({ className }: { className?: string }) {
  return (
    <Badge tone="warn" className={className}>
      <Sparkles className="h-3 w-3" /> NEW
    </Badge>
  );
}

export function Badge({
  children,
  className,
  tone = 'neutral',
  wrap,
}: {
  children: ReactNode;
  className?: string;
  tone?: 'neutral' | 'brand' | 'good' | 'bad' | 'warn' | 'info';
  /** Let long text wrap instead of running out of its row. */
  wrap?: boolean;
}) {
  const tones = {
    neutral: 'bg-surface-2 text-muted border-line',
    brand: 'bg-brand/12 text-brand-ink border-brand/25',
    good: 'bg-emerald-500/12 text-good-ink border-emerald-400/25',
    bad: 'bg-rose-500/12 text-bad-ink border-rose-400/25',
    warn: 'bg-amber-500/12 text-amber-700 dark:text-amber-300 border-amber-400/25',
    info: 'bg-sky-500/12 text-sky-700 dark:text-sky-300 border-sky-400/25',
  };
  return <span className={cn('inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-semibold', wrap ? 'max-w-full min-w-0 rounded-2xl break-words' : 'whitespace-nowrap', tones[tone], className)}>{children}</span>;
}

export const DIFFICULTY = [
  { label: 'Easy', tone: 'good' as const },
  { label: 'Medium', tone: 'info' as const },
  { label: 'Hard', tone: 'warn' as const },
  { label: 'Expert', tone: 'bad' as const },
];

export function DifficultyBadge({ level }: { level: 1 | 2 | 3 | 4 }) {
  const d = DIFFICULTY[level - 1];
  return <Badge tone={d.tone}>{d.label}</Badge>;
}

/* ------------------------------ Progress bars ----------------------------- */

export function ProgressBar({ value, className, barClassName, shimmer }: { value: number; className?: string; barClassName?: string; shimmer?: boolean }) {
  const pct = Math.max(0, Math.min(1, value)) * 100;
  return (
    <div className={cn('h-2 w-full overflow-hidden rounded-full bg-surface-2 dark:bg-line', className)}>
      <div className={cn('relative h-full rounded-full bg-brand-gradient transition-[width] duration-700 ease-out', barClassName)} style={{ width: `${pct}%` }}>
        {shimmer && pct > 0 && <div className="shimmer animate-shimmer absolute inset-0 rounded-full" />}
      </div>
    </div>
  );
}

export function ProgressRing({
  value,
  size = 64,
  stroke = 7,
  children,
  colors = ['#6366f1', '#22d3ee'],
  track = 'var(--am-line)',
}: {
  value: number;
  size?: number;
  stroke?: number;
  children?: ReactNode;
  colors?: [string, string];
  track?: string;
}) {
  const id = `ring${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const v = Math.max(0, Math.min(1, value));
  return (
    <div className="relative inline-grid place-items-center" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <defs>
          <linearGradient id={id} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0" stopColor={colors[0]} />
            <stop offset="1" stopColor={colors[1]} />
          </linearGradient>
        </defs>
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke={track} strokeWidth={stroke} />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={r}
          fill="none"
          stroke={`url(#${id})`}
          strokeWidth={stroke}
          strokeLinecap="round"
          strokeDasharray={c}
          strokeDashoffset={c * (1 - v)}
          style={{ transition: 'stroke-dashoffset 0.8s cubic-bezier(.3,1,.4,1)' }}
        />
      </svg>
      <div className="absolute inset-0 grid place-items-center">{children}</div>
    </div>
  );
}

/* --------------------------------- Inputs --------------------------------- */

export function Slider({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
  format,
  hint,
}: {
  label: ReactNode;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (v: number) => void;
  format?: (v: number) => string;
  hint?: string;
}) {
  const fill = ((value - min) / (max - min)) * 100;
  return (
    <label className="block" title={hint}>
      <div className="mb-1.5 flex items-baseline justify-between gap-2 text-sm">
        <span className="font-medium text-ink-soft">{label}</span>
        <span className="tabular rounded-md bg-surface-2 px-1.5 py-0.5 font-mono text-xs font-semibold text-ink">{format ? format(value) : value}</span>
      </div>
      <input
        type="range"
        className="am-range"
        min={min}
        max={max}
        step={step}
        value={value}
        style={{ ['--fill' as string]: `${fill}%` }}
        onChange={(e) => onChange(parseFloat(e.target.value))}
      />
    </label>
  );
}

export function Segmented<T extends string | number>({
  options,
  value,
  onChange,
  className,
  size = 'md',
}: {
  options: { value: T; label: ReactNode }[];
  value: T;
  onChange: (v: T) => void;
  className?: string;
  size?: 'sm' | 'md';
}) {
  return (
    <div className={cn('inline-flex flex-wrap gap-1 rounded-xl border border-line bg-surface-2 p-1', className)}>
      {options.map((o) => (
        <button
          key={String(o.value)}
          type="button"
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
          className={cn(
            'rounded-lg font-semibold transition-all',
            size === 'sm' ? 'px-2.5 py-1 text-xs' : 'px-3 py-1.5 text-sm',
            o.value === value ? 'bg-surface text-ink shadow-sm ring-1 ring-line-strong' : 'text-muted hover:text-ink',
          )}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Toggle({ checked, onChange, label, description }: { checked: boolean; onChange: (v: boolean) => void; label: ReactNode; description?: ReactNode }) {
  return (
    <button type="button" onClick={() => onChange(!checked)} className="flex w-full items-center justify-between gap-4 text-left">
      <span>
        <span className="block font-semibold text-ink">{label}</span>
        {description && <span className="block text-sm text-muted">{description}</span>}
      </span>
      <span className={cn('relative h-6 w-11 shrink-0 rounded-full transition-colors', checked ? 'bg-brand-gradient' : 'bg-line-strong')}>
        <span className={cn('absolute top-0.5 h-5 w-5 rounded-full bg-white shadow transition-all', checked ? 'left-[22px]' : 'left-0.5')} />
      </span>
    </button>
  );
}

export function NumberField({
  label,
  value,
  onChange,
  step = 1,
  min,
  max,
  suffix,
}: {
  label: ReactNode;
  value: number;
  onChange: (v: number) => void;
  step?: number;
  min?: number;
  max?: number;
  suffix?: string;
}) {
  return (
    <label className="block">
      <span className="mb-1.5 block text-sm font-medium text-ink-soft">{label}</span>
      <div className="flex items-center rounded-xl border border-line bg-surface-2 focus-within:border-brand">
        <input
          type="number"
          className="tabular w-full bg-transparent px-3 py-2 font-mono text-sm text-ink outline-none"
          value={Number.isFinite(value) ? value : ''}
          step={step}
          min={min}
          max={max}
          onChange={(e) => {
            const v = parseFloat(e.target.value);
            if (Number.isFinite(v)) onChange(v);
          }}
        />
        {suffix && <span className="pr-3 text-sm text-faint">{suffix}</span>}
      </div>
    </label>
  );
}

/* ---------------------------------- Stats --------------------------------- */

export function Stat({ label, value, sub, tone }: { label: ReactNode; value: ReactNode; sub?: ReactNode; tone?: 'good' | 'bad' | 'brand' }) {
  return (
    <div className="min-w-0 rounded-2xl border border-line bg-surface-2/60 px-3.5 py-2.5">
      <div className="text-xs leading-snug font-medium break-words text-muted">{label}</div>
      <div className={cn('mt-0.5 text-lg leading-snug font-semibold break-words text-ink', tone === 'good' && 'text-good-ink', tone === 'bad' && 'text-bad-ink', tone === 'brand' && 'text-brand-ink')}>{value}</div>
      {sub && <div className="text-xs leading-snug break-words text-faint">{sub}</div>}
    </div>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="rounded-md border border-line-strong bg-surface-2 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-muted">{children}</kbd>;
}

/* ---------------------------------- Modal --------------------------------- */

export function Modal({ open, onClose, children, className, labelledBy }: { open: boolean; onClose: () => void; children: ReactNode; className?: string; labelledBy?: string }) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);
  if (!open) return null;
  return createPortal(
    <div className="fixed inset-0 z-50 grid place-items-center p-6" role="dialog" aria-modal="true" aria-labelledby={labelledBy}>
      <div className="absolute inset-0 bg-black/55 backdrop-blur-sm" onClick={onClose} />
      <div className={cn('animate-pop card relative max-h-[90vh] w-full max-w-lg overflow-auto p-6', className)}>
        <button type="button" onClick={onClose} className="absolute top-4 right-4 rounded-lg p-1 text-muted hover:bg-surface-2 hover:text-ink" aria-label="Close">
          <X className="h-5 w-5" />
        </button>
        {children}
      </div>
    </div>,
    document.body,
  );
}

/* --------------------------------- Layout --------------------------------- */

export function PageHeader({ title, subtitle, icon, right, eyebrow }: { title: ReactNode; subtitle?: ReactNode; icon?: ReactNode; right?: ReactNode; eyebrow?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4 sm:mb-8">
      <div className="flex min-w-0 items-start gap-3 sm:items-center sm:gap-4">
        {icon && (
          <div className="grid h-11 w-11 shrink-0 place-items-center rounded-2xl bg-brand-gradient text-white shadow-lg shadow-brand/30 sm:h-14 sm:w-14 [&_svg]:h-6 [&_svg]:w-6 sm:[&_svg]:h-7 sm:[&_svg]:w-7">
            {icon}
          </div>
        )}
        <div className="min-w-0">
          {eyebrow && <div className="mb-1 text-xs font-bold tracking-widest text-brand-ink uppercase">{eyebrow}</div>}
          <h1 className="font-display text-2xl font-bold tracking-tight text-ink sm:text-3xl">{title}</h1>
          {subtitle && <p className="mt-1 max-w-2xl text-[0.95rem] text-muted sm:text-base">{subtitle}</p>}
        </div>
      </div>
      {right}
    </div>
  );
}

export function SectionTitle({ children, right, className }: { children: ReactNode; right?: ReactNode; className?: string }) {
  return (
    <div className={cn('mb-4 flex items-center justify-between gap-3', className)}>
      <h2 className="font-display text-xl font-bold text-ink">{children}</h2>
      {right}
    </div>
  );
}
