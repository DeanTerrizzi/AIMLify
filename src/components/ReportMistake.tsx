import { ExternalLink } from 'lucide-react';
import { appInfo, openExternal, REPO_URL } from '@/lib/platform';
import { cn } from '@/lib/util';

export type ContentKind = 'Lesson' | 'Problem' | 'Lab' | 'Project step' | 'Flashcard' | 'Exam question' | 'Glossary';

/** GitHub's form for mistakes (.github/ISSUE_TEMPLATE/mistake.yml), filled in with the page and the app version, nothing else. */
export function mistakeUrl(kind: ContentKind, title: string, id?: string): string {
  const short = title.replace(/\s+/g, ' ').trim().slice(0, 100);
  const fields = new URLSearchParams({ template: 'mistake.yml', title: `Mistake: ${short || kind}`, where: `${kind}: ${short}${id ? ` (${id})` : ''}`, version: appInfo.version });
  return `${REPO_URL}/issues/new?${fields}`;
}

/** A quiet line at the end of a page. */
export function ReportMistake({ kind, title, id, className }: { kind: ContentKind; title: string; id?: string; className?: string }) {
  return (
    <p className={cn('text-center text-xs text-faint', className)}>
      Spotted a mistake?{' '}
      <button type="button" onClick={() => openExternal(mistakeUrl(kind, title, id))} className="font-semibold text-muted hover:text-ink hover:underline" title="Opens a form on GitHub, which needs a free account">
        Report it on GitHub <ExternalLink className="ml-0.5 inline h-3 w-3 align-baseline" aria-hidden />
      </button>
    </p>
  );
}
