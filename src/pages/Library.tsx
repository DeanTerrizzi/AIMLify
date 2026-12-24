import { Link } from 'react-router-dom';
import { ArrowRight, BookMarked, FileText, Library as LibraryIcon, StickyNote } from 'lucide-react';
import { ReadingItem } from '@/components/GoDeeper';
import { Card, PageHeader, SectionTitle } from '@/components/ui';
import { tracks } from '@/content';
import { glossary } from '@/content/glossary';
import { Icon } from '@/content/icons';
import { SHELF } from '@/content/readings';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

export function Library() {
  const noteCount = useProgress((s) => Object.values(s.notes).filter((n) => n.text.trim()).length);
  const tiles = [
    { to: '/glossary', title: 'Glossary', body: `${glossary.length} terms in plain words, each linked to its lesson.`, icon: BookMarked, color: 'from-sky-400 to-indigo-500' },
    { to: '/notes', title: 'My notes', body: noteCount ? `${noteCount} lesson${noteCount === 1 ? '' : 's'} with notes. Export them as Markdown.` : 'Notes you write on lessons collect here.', icon: StickyNote, color: 'from-amber-400 to-orange-500' },
  ];
  return (
    <div>
      <PageHeader eyebrow="Library" title="Library" subtitle="Reference material for the whole path: a glossary, your own notes, a printable cheat sheet for every module, and the books and courses worth reading next." icon={<LibraryIcon className="h-7 w-7" />} />
      <div className="grid gap-5 md:grid-cols-2">
        {tiles.map((t) => (
          <Link key={t.to} to={t.to} className="card group flex items-center gap-4 p-5 transition-all hover:-translate-y-0.5 hover:border-line-strong">
            <div className={cn('grid h-14 w-14 shrink-0 place-items-center rounded-2xl bg-gradient-to-br text-white', t.color)}>
              <t.icon className="h-7 w-7" />
            </div>
            <div className="min-w-0 flex-1">
              <div className="font-display text-xl font-bold text-ink">{t.title}</div>
              <div className="text-sm text-muted">{t.body}</div>
            </div>
            <ArrowRight className="h-5 w-5 text-faint transition-transform group-hover:translate-x-1" />
          </Link>
        ))}
      </div>

      <div className="mt-8 grid gap-6 lg:grid-cols-[minmax(0,1fr)_400px]">
        <Card className="p-5 sm:p-6">
          <SectionTitle>Cheat sheets</SectionTitle>
          <p className="mb-4 text-sm text-muted">Every module on one page: lesson summaries, key formulas and key ideas. Print them, save them as PDF, or keep them as Markdown.</p>
          <div className="space-y-5">
            {tracks.map((t) => (
              <div key={t.id}>
                <div className={cn('mb-2 text-xs font-bold tracking-wide uppercase', t.theme.text)}>{t.title}</div>
                <div className="grid gap-1.5 sm:grid-cols-2">
                  {t.modules.map((m) => (
                    <Link key={m.id} to={`/cheatsheet/${m.id}`} className="flex min-w-0 items-center gap-2 rounded-xl border border-line px-3 py-2 text-sm text-ink-soft transition-colors hover:border-line-strong hover:text-ink">
                      <Icon name={m.icon} className="h-4 w-4 shrink-0 text-faint" />
                      <span className="leading-snug">{m.title}</span>
                      <FileText className="ml-auto h-3.5 w-3.5 shrink-0 text-faint" />
                    </Link>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </Card>
        <Card className="p-5 sm:p-6 lg:self-start">
          <SectionTitle>The bookshelf</SectionTitle>
          <p className="mb-3 text-sm text-muted">The books and courses AIMLify's modules point to most. Free ones open in your browser.</p>
          <div className="-mx-1">
            {SHELF.map((r) => (
              <ReadingItem key={r.title} r={r} />
            ))}
          </div>
        </Card>
      </div>
    </div>
  );
}
