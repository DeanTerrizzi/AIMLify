import { BookOpen, ExternalLink, FileText, GraduationCap, Globe, Library } from 'lucide-react';
import type { Reading, ReadingKind } from '@/content/readings';
import { openExternal } from '@/lib/platform';
import { cn } from '@/lib/util';

const KIND_ICON: Record<ReadingKind, typeof BookOpen> = { book: BookOpen, paper: FileText, course: GraduationCap, site: Globe };
const KIND_LABEL: Record<ReadingKind, string> = { book: 'Book', paper: 'Paper', course: 'Course', site: 'Online' };

export function ReadingItem({ r }: { r: Reading }) {
  const Cmp = KIND_ICON[r.kind];
  const body = (
    <>
      <Cmp className="mt-0.5 h-4 w-4 shrink-0 text-faint" />
      <span className="min-w-0 flex-1">
        <span className="block text-sm font-semibold text-ink">
          {r.title}
          {r.url && <ExternalLink className="ml-1 inline h-3 w-3 align-baseline text-faint" />}
        </span>
        <span className="block text-xs text-muted">
          {KIND_LABEL[r.kind]} · {r.by}
          {r.url && !/\bfree\b/i.test(r.by) ? ' · free' : ''}
        </span>
        {r.where && <span className="block text-xs text-faint">{r.where}</span>}
      </span>
    </>
  );
  return r.url ? (
    <button type="button" onClick={() => openExternal(r.url!)} className="flex w-full items-start gap-2.5 rounded-xl px-2.5 py-2 text-left hover:bg-surface-2">
      {body}
    </button>
  ) : (
    <div className="flex items-start gap-2.5 px-2.5 py-2">{body}</div>
  );
}

/** A collapsible "Go deeper" list of further reading for a module. */
export function GoDeeper({ readings, title = 'Go deeper', className }: { readings: Reading[]; title?: string; className?: string }) {
  if (!readings.length) return null;
  return (
    <details className={cn('group rounded-2xl border border-line bg-surface', className)}>
      <summary className="flex cursor-pointer list-none items-center gap-2 px-4 py-3 text-sm font-bold text-ink">
        <Library className="h-4 w-4 text-brand-ink" /> {title}
        <span className="text-xs font-semibold text-faint">({readings.length})</span>
        <span className="ml-auto text-xs font-semibold text-faint group-open:hidden">Show</span>
        <span className="ml-auto hidden text-xs font-semibold text-faint group-open:inline">Hide</span>
      </summary>
      <div className="border-t border-line p-1.5">
        {readings.map((r) => (
          <ReadingItem key={`${r.title}-${r.where ?? ''}`} r={r} />
        ))}
      </div>
    </details>
  );
}
