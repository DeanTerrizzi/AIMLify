import type { ReactNode } from 'react';
import { Dices } from 'lucide-react';
import { DidNotLoad, ErrorBoundary } from '@/components/ErrorBoundary';
import { Button } from '@/components/ui';
import { cn } from '@/lib/util';
import { isLoadFailure } from '@/lib/web';

export interface WidgetProps {
  compact?: boolean;
  [key: string]: unknown;
}

/** Read an optional numeric/string/boolean prop passed from lesson Markdown. */
export function num(props: WidgetProps, key: string, fallback: number): number {
  const v = props[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}
export function str<T extends string>(props: WidgetProps, key: string, fallback: T): T {
  const v = props[key];
  return typeof v === 'string' ? (v as T) : fallback;
}
export function bool(props: WidgetProps, key: string, fallback: boolean): boolean {
  const v = props[key];
  return typeof v === 'boolean' ? v : fallback;
}

export function LabFrame({
  compact,
  controls,
  children,
  stats,
  footer,
  actions,
}: {
  compact?: boolean;
  controls?: ReactNode;
  children: ReactNode;
  stats?: ReactNode;
  footer?: ReactNode;
  actions?: ReactNode;
}) {
  if (compact) {
    return (
      <div className="space-y-4">
        {stats && <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">{stats}</div>}
        <div className="min-w-0 space-y-4">{children}</div>
        {controls && <div className="grid gap-x-6 gap-y-4 sm:grid-cols-2">{controls}</div>}
        {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
        {footer}
      </div>
    );
  }
  return (
    <div className="grid gap-6 xl:grid-cols-[300px_minmax(0,1fr)]">
      <div className="order-2 space-y-5 self-start rounded-2xl border border-line bg-surface-2/40 p-5 xl:order-none">
        {controls}
        {actions && <div className="flex flex-wrap gap-2 pt-1">{actions}</div>}
      </div>
      <div className="order-1 min-w-0 space-y-4 xl:order-none">
        {stats && <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">{stats}</div>}
        {children}
        {footer}
      </div>
    </div>
  );
}

export function RerollButton({ onClick, label = 'New simulation' }: { onClick: () => void; label?: string }) {
  return (
    <Button variant="secondary" size="sm" onClick={onClick}>
      <Dices className="h-4 w-4" /> {label}
    </Button>
  );
}

export function ChartCard({ title, children, className, right }: { title?: ReactNode; children: ReactNode; className?: string; right?: ReactNode }) {
  return (
    <div className={cn('rounded-2xl border border-line bg-surface p-4', className)}>
      {(title || right) && (
        <div className="mb-2 flex items-center justify-between gap-3">
          {title && <div className="text-sm font-semibold text-ink">{title}</div>}
          {right}
        </div>
      )}
      {children}
    </div>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="text-xs leading-relaxed text-muted">{children}</p>;
}

export function WidgetErrorBoundary({ children, name }: { children: ReactNode; name: string }) {
  return (
    <ErrorBoundary
      resetKey={name}
      fallback={(error) =>
        isLoadFailure(error) ? (
          <DidNotLoad what="lab" />
        ) : (
          <div className="rounded-2xl border border-rose-400/40 bg-rose-500/[0.06] p-4 text-sm text-bad-ink">
            The “{name}” lab hit a snag: {error.message}
          </div>
        )
      }
    >
      {children}
    </ErrorBoundary>
  );
}
