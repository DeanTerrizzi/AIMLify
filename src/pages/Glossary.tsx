import { useEffect, useMemo, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { BookMarked, BookOpen, Search } from 'lucide-react';
import { Markdown } from '@/components/Markdown';
import { ReportMistake } from '@/components/ReportMistake';
import { PageHeader } from '@/components/ui';
import { lessonById } from '@/content';
import { glossary, type GlossaryEntry } from '@/content/glossary';
import { cn } from '@/lib/util';

function matches(g: GlossaryEntry, q: string): boolean {
  if (!q) return true;
  const hay = `${g.term} ${g.aka.join(' ')}`.toLowerCase();
  return q
    .toLowerCase()
    .split(/\s+/)
    .filter(Boolean)
    .every((t) => hay.includes(t));
}

export function Glossary() {
  const location = useLocation();
  const [q, setQ] = useState('');
  const [highlight, setHighlight] = useState<string | null>(null);
  const shown = useMemo(() => glossary.filter((g) => matches(g, q) || (q.length > 3 && g.definition.toLowerCase().includes(q.toLowerCase()))), [q]);
  const letters = useMemo(() => [...new Set(glossary.map((g) => g.letter))], []);
  const groups = useMemo(() => {
    const m = new Map<string, GlossaryEntry[]>();
    for (const g of shown) m.set(g.letter, [...(m.get(g.letter) ?? []), g]);
    return [...m.entries()];
  }, [shown]);

  // Deep links (from search): /glossary#g-<slug> scrolls to the term and highlights it.
  useEffect(() => {
    const slug = location.hash.replace(/^#g-/, '');
    if (!slug) return;
    setQ('');
    setHighlight(slug);
    const t = setTimeout(() => document.getElementById(`g-${slug}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' }), 60);
    return () => clearTimeout(t);
  }, [location.hash]);

  return (
    <div className="mx-auto max-w-4xl">
      <PageHeader
        eyebrow="Library"
        title="Glossary"
        subtitle={`${glossary.length} terms in plain words, from "accuracy" to "zero-shot", each linked to the lesson that teaches it.`}
        icon={<BookMarked className="h-7 w-7" />}
      />
      <div className="sticky top-0 z-10 -mx-4 mb-6 border-b border-line bg-bg/85 px-4 py-3 backdrop-blur sm:mx-0 sm:rounded-2xl sm:border">
        <label className="flex items-center gap-2 rounded-xl border border-line bg-surface px-3">
          <Search className="h-4 w-4 text-faint" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Find a term…" aria-label="Find a term" className="h-11 flex-1 bg-transparent text-ink outline-none placeholder:text-faint" />
        </label>
        {!q && (
          <div className="mt-2 flex flex-wrap gap-1">
            {letters.map((l) => (
              <button key={l} type="button" onClick={() => document.getElementById(`letter-${l}`)?.scrollIntoView({ behavior: 'smooth', block: 'start' })} className="h-8 min-w-8 rounded-lg px-1.5 text-sm font-bold text-muted hover:bg-surface-2 hover:text-ink">
                {l}
              </button>
            ))}
          </div>
        )}
      </div>

      {shown.length === 0 && <p className="py-10 text-center text-muted">No term matches “{q}”. Try the search (⌘/Ctrl K) to look through lessons too.</p>}
      <div className="space-y-8">
        {groups.map(([letter, entries]) => (
          <section key={letter} id={`letter-${letter}`} className="scroll-mt-40">
            <h2 className="mb-3 font-display text-2xl font-bold text-ink">{letter}</h2>
            <div className="grid gap-3">
              {entries.map((g) => {
                const lesson = g.lesson ? lessonById[g.lesson] : undefined;
                return (
                  <article key={g.slug} id={`g-${g.slug}`} className={cn('scroll-mt-40 rounded-2xl border bg-surface p-4 transition-colors', highlight === g.slug ? 'border-brand ring-2 ring-brand/30' : 'border-line')}>
                    <div className="flex flex-wrap items-baseline gap-x-2">
                      <h3 className="font-display text-lg font-bold text-ink">{g.term}</h3>
                      {g.aka.length > 0 && <span className="text-sm text-faint">also {g.aka.join(', ')}</span>}
                    </div>
                    <div className="mt-1">
                      <Markdown small>{g.definition}</Markdown>
                    </div>
                    {lesson && (
                      <Link to={`/lesson/${lesson.id}`} className="mt-2 inline-flex items-center gap-1.5 text-sm font-semibold text-brand-ink hover:underline">
                        <BookOpen className="h-3.5 w-3.5" /> Learn it: {lesson.title}
                      </Link>
                    )}
                  </article>
                );
              })}
            </div>
          </section>
        ))}
      </div>
      <ReportMistake kind="Glossary" title={groups.length === 1 && shown.length === 1 ? shown[0].term : ''} className="mt-8" />
    </div>
  );
}
