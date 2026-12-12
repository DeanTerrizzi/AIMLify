import { useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { CircleCheck, Eye, Search, Target } from 'lucide-react';
import { Badge, DifficultyBadge, NewBadge, PageHeader, Segmented } from '@/components/ui';
import { PROBLEM_TOPICS } from '@/content/curriculum';
import { Icon } from '@/content/icons';
import { problems } from '@/content';
import { newestAdded } from '@/content/releases';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

const newestProblem = newestAdded(problems);

export function Practice() {
  const [params, setParams] = useSearchParams();
  const topic = params.get('topic') ?? 'all';
  const [difficulty, setDifficulty] = useState<number>(0);
  const [status, setStatus] = useState<'all' | 'todo' | 'solved'>('all');
  const [q, setQ] = useState('');
  const records = useProgress((s) => s.problems);
  const strip = useRef<HTMLDivElement>(null);

  // On phones the topic chips scroll sideways: keep the chosen one in view (a link such as ?topic=safety may pick one far to the right).
  useEffect(() => {
    const box = strip.current;
    const chip = box?.querySelector<HTMLElement>('[aria-pressed="true"]');
    if (!box || !chip || box.scrollWidth <= box.clientWidth) return;
    box.scrollLeft = chip.offsetLeft - (box.clientWidth - chip.offsetWidth) / 2;
  }, [topic]);

  const filtered = useMemo(() => {
    const terms = q.toLowerCase().split(/\s+/).filter(Boolean);
    return problems.filter((p) => {
      if (topic !== 'all' && p.topic !== topic) return false;
      if (difficulty && p.difficulty !== difficulty) return false;
      const solved = records[p.id]?.status === 'solved';
      if (status === 'todo' && solved) return false;
      if (status === 'solved' && !solved) return false;
      if (terms.length) {
        const hay = `${p.title} ${p.tags.join(' ')} ${p.topic}`.toLowerCase();
        if (!terms.every((t) => hay.includes(t))) return false;
      }
      return true;
    });
  }, [topic, difficulty, status, q, records]);

  const solvedCount = problems.filter((p) => records[p.id]?.status === 'solved').length;
  const byDiff = [1, 2, 3, 4].map((d) => ({ d, total: problems.filter((p) => p.difficulty === d).length, solved: problems.filter((p) => p.difficulty === d && records[p.id]?.status === 'solved').length }));

  return (
    <div>
      <PageHeader
        eyebrow="Practice Arena"
        title="Interview-grade problems"
        subtitle="ML coding challenges, system design, transformers and LLMs, statistics, napkin math and more, in the styles that AI labs, big tech and startups interview with. Hints cost a little XP; solutions are always there when you need them."
        icon={<Target className="h-7 w-7" />}
        right={
          <div className="flex gap-2">
            {byDiff.map(({ d, total, solved }) => (
              <div key={d} className="rounded-2xl border border-line bg-surface px-3 py-2 text-center">
                <DifficultyBadge level={d as 1 | 2 | 3 | 4} />
                <div className="mt-1 text-sm font-bold text-ink tabular">
                  {solved}/{total}
                </div>
              </div>
            ))}
          </div>
        }
      />

      <div ref={strip} className="relative mb-5 -mx-4 flex gap-2 overflow-x-auto px-4 pb-1 sm:mx-0 sm:flex-wrap sm:overflow-visible sm:px-0">
        <TopicChip active={topic === 'all'} onClick={() => setParams({})} icon="Sparkles" label={`All (${problems.length})`} />
        {PROBLEM_TOPICS.map((t) => {
          const n = problems.filter((p) => p.topic === t.id).length;
          if (!n) return null;
          return <TopicChip key={t.id} active={topic === t.id} onClick={() => setParams({ topic: t.id })} icon={t.icon} label={`${t.title} (${n})`} />;
        })}
      </div>

      <div className="mb-6 flex flex-wrap items-center gap-3">
        <div className="flex min-w-60 flex-1 items-center gap-2 rounded-xl border border-line bg-surface px-3">
          <Search className="h-4 w-4 text-faint" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search problems or tags…" className="h-10 flex-1 bg-transparent text-sm text-ink outline-none placeholder:text-faint" />
        </div>
        <Segmented
          value={difficulty}
          onChange={setDifficulty}
          options={[
            { value: 0, label: 'Any level' },
            { value: 1, label: 'Easy' },
            { value: 2, label: 'Medium' },
            { value: 3, label: 'Hard' },
            { value: 4, label: 'Expert' },
          ]}
        />
        <Segmented
          value={status}
          onChange={setStatus}
          options={[
            { value: 'all', label: 'All' },
            { value: 'todo', label: 'To do' },
            { value: 'solved', label: `Solved (${solvedCount})` },
          ]}
        />
      </div>

      {filtered.length === 0 ? (
        <div className="card p-10 text-center text-muted">No problems match those filters.</div>
      ) : (
        <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
          {filtered.map((p) => {
            const rec = records[p.id];
            const t = PROBLEM_TOPICS.find((x) => x.id === p.topic);
            const isNew = newestProblem !== null && p.added === newestProblem && rec?.status !== 'solved';
            return (
              <Link key={p.id} to={`/practice/${p.id}${topic !== 'all' ? `?topic=${topic}` : ''}`} className={cn('card group flex flex-col p-4 transition-all hover:-translate-y-0.5 hover:border-line-strong', rec?.status === 'solved' && 'border-emerald-400/35')}>
                <div className="flex items-start gap-3">
                  <div className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-brand/12 text-brand-ink">
                    <Icon name={t?.icon ?? 'Target'} className="h-4.5 w-4.5" />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="font-semibold text-ink group-hover:text-brand-ink">{p.title}</div>
                    <div className="text-xs text-faint">{t?.title}</div>
                  </div>
                  {rec?.status === 'solved' ? <CircleCheck className="h-5 w-5 text-good" /> : rec?.status === 'revealed' ? <Eye className="h-5 w-5 text-faint" /> : null}
                </div>
                <div className="mt-auto flex flex-wrap items-center gap-1.5 pt-4">
                  {isNew && <NewBadge />}
                  <DifficultyBadge level={p.difficulty} />
                  {p.kind === 'code' && <Badge tone="info">Python</Badge>}
                  {p.tags.slice(0, isNew ? 1 : 2).map((tag) => (
                    <Badge key={tag}>{tag}</Badge>
                  ))}
                  <span className="ml-auto text-xs font-semibold text-brand-ink">+{p.xp} XP</span>
                </div>
              </Link>
            );
          })}
        </div>
      )}
    </div>
  );
}

function TopicChip({ active, onClick, icon, label }: { active: boolean; onClick: () => void; icon: string; label: string }) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={cn('inline-flex shrink-0 items-center gap-1.5 rounded-full border px-3 py-1.5 text-sm font-semibold whitespace-nowrap transition-all', active ? 'border-transparent bg-brand-gradient text-white shadow-md shadow-brand/25' : 'border-line bg-surface text-muted hover:text-ink')}
    >
      <Icon name={icon} className="h-3.5 w-3.5" /> {label}
    </button>
  );
}
