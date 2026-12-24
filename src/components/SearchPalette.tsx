import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';
import { BookMarked, BookOpen, CornerDownLeft, FlaskConical, FolderGit2, Gamepad2, GraduationCap, Search, Target } from 'lucide-react';
import { lessons, moduleById, problems, trackById } from '@/content';
import { exams } from '@/content/exams';
import { glossary } from '@/content/glossary';
import { projects } from '@/content/projects';
import { LABS } from '@/widgets/registry';
import { cn } from '@/lib/util';
import { useUI } from '@/store/ui';

interface Item {
  kind: 'Lesson' | 'Problem' | 'Lab' | 'Project' | 'Exam' | 'Term' | 'Page';
  title: string;
  sub: string;
  to: string;
  haystack: string;
}

const PAGES: Item[] = [
  { kind: 'Page', title: 'Your path: from zero to PhD', sub: 'Every stage, and a placement quiz to find where to start', to: '/path', haystack: 'path roadmap start placement quiz beginner phd stages where to start' },
  { kind: 'Page', title: 'Library', sub: 'Glossary, notes, cheat sheets and books', to: '/library', haystack: 'library glossary notes cheat sheets books reading bookshelf' },
  { kind: 'Page', title: 'Glossary', sub: 'Terms in plain words', to: '/glossary', haystack: 'glossary terms definitions dictionary jargon' },
  { kind: 'Page', title: 'My notes', sub: 'Your notes on lessons; export as Markdown', to: '/notes', haystack: 'notes my notes export markdown' },
  { kind: 'Page', title: 'Coding Round', sub: 'A timed coding judge with hidden tests', to: '/interview/coding-round', haystack: 'coding round judge timed leetcode algorithms hidden tests ai-assisted interview' },
  { kind: 'Page', title: 'Interview Loop', sub: 'A full onsite, round by round, for your role', to: '/interview/loop', haystack: 'interview loop onsite rounds full day behavioural system design coding' },
  { kind: 'Page', title: 'Portfolio projects', sub: 'Build real repos you can put on GitHub', to: '/projects', haystack: 'projects portfolio github repo build export resume' },
  { kind: 'Page', title: 'Track exams', sub: 'Timed exams, one per track', to: '/exams', haystack: 'exams exam test timed certificate pass score' },
  { kind: 'Page', title: 'Napkin Math Sprint', sub: 'Estimate memory, FLOPs, latency and cost', to: '/interview/napkin-math', haystack: 'napkin math estimation back of envelope flops memory gpu cost latency' },
  { kind: 'Page', title: 'Training Run Doctor', sub: 'Diagnose broken training runs from loss curves', to: '/interview/training-doctor', haystack: 'training doctor debug loss curves overfitting learning rate leakage' },
  { kind: 'Page', title: 'Mock Interview', sub: 'Timed problems in the style of your role', to: '/interview/mock', haystack: 'mock interview timed practice ml engineer ai engineer research' },
  { kind: 'Page', title: 'Metrics & Probability Gauntlet', sub: 'Precision, recall, AUC and Bayes at speed', to: '/interview/gauntlet', haystack: 'gauntlet metrics precision recall f1 auc bayes probability streak' },
  { kind: 'Page', title: 'Tensor Shape Sprint', sub: 'What shape comes out?', to: '/interview/shapes', haystack: 'tensor shapes pytorch broadcasting matmul attention conv sprint' },
  { kind: 'Page', title: 'Flashcards', sub: 'Spaced-repetition review', to: '/flashcards', haystack: 'flashcards review memory formulas' },
  { kind: 'Page', title: 'Settings', sub: 'Theme, sound, data', to: '/settings', haystack: 'settings theme dark light sound export import' },
  { kind: 'Page', title: 'Profile & Badges', sub: 'Stats and achievements', to: '/profile', haystack: 'profile achievements badges stats level' },
];

function score(item: Item, terms: string[]): number {
  let s = 0;
  const title = item.title.toLowerCase();
  for (const t of terms) {
    if (title.startsWith(t)) s += 6;
    else if (title.includes(t)) s += 4;
    else if (item.haystack.includes(t)) s += 1;
    else return 0;
  }
  return s;
}

export function SearchPalette() {
  const open = useUI((s) => s.searchOpen);
  const setOpen = useUI((s) => s.setSearchOpen);
  const navigate = useNavigate();
  const [q, setQ] = useState('');
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  // The full placeholder doesn't fit a phone's search box, especially with large text.
  const narrow = window.matchMedia?.('(max-width: 639px)').matches ?? false;

  const index = useMemo<Item[]>(
    () => [
      ...lessons.map((l) => ({ kind: 'Lesson' as const, title: l.title, sub: moduleById[l.moduleId]?.title ?? '', to: `/lesson/${l.id}`, haystack: `${l.title} ${l.summary} ${l.tags.join(' ')}`.toLowerCase() })),
      ...LABS.map((l) => ({ kind: 'Lab' as const, title: l.title, sub: l.category, to: `/labs/${l.id}`, haystack: `${l.title} ${l.description} ${l.category}`.toLowerCase() })),
      ...projects.map((p) => ({ kind: 'Project' as const, title: p.title, sub: p.tagline, to: `/projects/${p.id}`, haystack: `${p.title} ${p.tagline} ${p.repo} ${p.steps.map((x) => x.title).join(' ')} project portfolio`.toLowerCase() })),
      ...exams.map((e) => ({ kind: 'Exam' as const, title: e.title, sub: `${e.minutes} minutes · ${trackById[e.trackId]?.title ?? ''}`, to: `/exams/${e.trackId}`, haystack: `${e.title} ${e.topics.map((t) => t.title).join(' ')} exam test`.toLowerCase() })),
      ...glossary.map((g) => ({ kind: 'Term' as const, title: g.term, sub: g.definition.replace(/\$[^$]*\$/g, '…').slice(0, 90), to: `/glossary#g-${g.slug}`, haystack: `${g.term} ${g.aka.join(' ')} glossary definition`.toLowerCase() })),
      ...problems.map((p) => ({ kind: 'Problem' as const, title: p.title, sub: p.tags.slice(0, 3).join(' · '), to: `/practice/${p.id}`, haystack: `${p.title} ${p.tags.join(' ')} ${p.topic}`.toLowerCase() })),
      ...PAGES,
    ],
    [],
  );

  const results = useMemo(() => {
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    if (!terms.length) return index.filter((i) => i.kind === 'Lesson').slice(0, 8);
    return index
      .map((i) => ({ i, s: score(i, terms) }))
      .filter((x) => x.s > 0)
      .sort((a, b) => b.s - a.s)
      .slice(0, 12)
      .map((x) => x.i);
  }, [q, index]);

  useEffect(() => {
    if (open) {
      setQ('');
      setActive(0);
      setTimeout(() => inputRef.current?.focus(), 10);
    }
  }, [open]);
  useEffect(() => setActive(0), [q]);

  if (!open) return null;
  const go = (item: Item | undefined) => {
    if (!item) return;
    setOpen(false);
    navigate(item.to);
  };
  const icon = { Lesson: BookOpen, Problem: Target, Lab: FlaskConical, Project: FolderGit2, Exam: GraduationCap, Term: BookMarked, Page: Gamepad2 };

  return createPortal(
    <div className="fixed inset-0 z-[70] flex items-start justify-center p-6 pt-[12vh]" onKeyDown={(e) => e.key === 'Escape' && setOpen(false)}>
      <div className="absolute inset-0 bg-black/50 backdrop-blur-sm" onClick={() => setOpen(false)} />
      <div className="animate-pop card relative w-full max-w-xl overflow-hidden p-0">
        <div className="flex items-center gap-3 border-b border-line px-4">
          <Search className="h-5 w-5 text-faint" />
          <input
            ref={inputRef}
            value={q}
            onChange={(e) => setQ(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'ArrowDown') {
                e.preventDefault();
                setActive((a) => Math.min(results.length - 1, a + 1));
              } else if (e.key === 'ArrowUp') {
                e.preventDefault();
                setActive((a) => Math.max(0, a - 1));
              } else if (e.key === 'Enter') go(results[active]);
            }}
            placeholder={narrow ? 'Search everything…' : 'Search lessons, labs, projects, terms…'}
            className="h-14 flex-1 bg-transparent text-base text-ink outline-none placeholder:text-faint"
          />
        </div>
        <div className="max-h-[50vh] overflow-y-auto p-2">
          {results.length === 0 && <div className="px-3 py-8 text-center text-sm text-muted">Nothing found for “{q}”.</div>}
          {results.map((r, i) => {
            const Cmp = icon[r.kind];
            return (
              <button
                key={r.kind + r.to}
                type="button"
                onMouseEnter={() => setActive(i)}
                onClick={() => go(r)}
                className={cn('flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left', i === active ? 'bg-surface-2' : '')}
              >
                <Cmp className="h-4.5 w-4.5 shrink-0 text-brand-ink" />
                <div className="min-w-0 flex-1">
                  <div className="line-clamp-2 text-sm font-semibold text-ink">{r.title}</div>
                  <div className="truncate text-xs text-muted">{r.sub}</div>
                </div>
                <span className="text-[11px] font-semibold text-faint">{r.kind}</span>
                {i === active && <CornerDownLeft className="h-4 w-4 text-faint" />}
              </button>
            );
          })}
        </div>
      </div>
    </div>,
    document.body,
  );
}
