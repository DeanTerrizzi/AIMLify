import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, BookOpen, CircleCheck, Lightbulb } from 'lucide-react';
import { Markdown } from '@/components/Markdown';
import { ReportMistake } from '@/components/ReportMistake';
import { Badge } from '@/components/ui';
import { Icon } from '@/content/icons';
import { lessonById } from '@/content';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { LabRenderer, useLabInteraction } from '@/widgets';
import { labById } from '@/widgets/registry';
import { NotFound } from './NotFound';

export function LabPage() {
  const { labId } = useParams();
  const lab = labId ? labById[labId] : undefined;
  const interaction = useLabInteraction(lab?.id);
  const explored = useProgress((s) => (lab ? Boolean(s.labs[lab.id]) : false));
  const [tried, setTried] = useState<Record<number, boolean>>({});

  useEffect(() => {
    setTried({});
  }, [lab]);

  if (!lab) return <NotFound />;
  const related = (lab.related ?? []).map((id) => lessonById[id]).filter(Boolean);

  return (
    <div>
      <Link to="/labs" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> All labs
      </Link>
      <div className="mb-6 flex items-start gap-3 sm:items-center sm:gap-4">
        <div className="grid h-11 w-11 shrink-0 place-items-center rounded-2xl bg-brand-gradient text-white shadow-lg shadow-brand/30 sm:h-14 sm:w-14">
          <Icon name={lab.icon} className="h-6 w-6 sm:h-7 sm:w-7" />
        </div>
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="font-display text-2xl font-bold tracking-tight text-ink sm:text-3xl">{lab.title}</h1>
            <Badge tone={lab.level === 'Beginner' ? 'good' : lab.level === 'Intermediate' ? 'info' : 'warn'}>{lab.level}</Badge>
          </div>
          <div className="mt-1 text-muted">
            <Markdown small className="[&_p]:m-0">{lab.description}</Markdown>
          </div>
        </div>
      </div>

      <div className="card p-4 sm:p-6" {...interaction}>
        <LabRenderer id={lab.id} />
      </div>
      {!explored && <p className="mt-2 text-center text-xs text-faint">Try the controls to explore this lab (+15 XP the first time).</p>}

      <div className="mt-6 grid gap-6 lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="card p-6">
          <div className="mb-4 flex items-center gap-2 font-display text-lg font-bold text-ink">
            <Lightbulb className="h-5 w-5 text-amber-500" /> Try these experiments
          </div>
          <div className="space-y-2">
            {lab.experiments.map((e, i) => (
              <button
                key={i}
                type="button"
                onClick={() => setTried((t) => ({ ...t, [i]: !t[i] }))}
                className={cn('flex w-full items-start gap-3 rounded-xl border px-4 py-3 text-left transition-all', tried[i] ? 'border-emerald-400/40 bg-emerald-500/[0.06]' : 'border-line hover:border-line-strong')}
              >
                <span className={cn('mt-0.5 grid h-5 w-5 shrink-0 place-items-center rounded-full border-2', tried[i] ? 'border-emerald-500 bg-emerald-500 text-white' : 'border-line-strong')}>{tried[i] && <CircleCheck className="h-3.5 w-3.5" />}</span>
                <Markdown small className="min-w-0 [&_p]:m-0">{e}</Markdown>
              </button>
            ))}
          </div>
        </div>
        {related.length > 0 && (
          <div className="card self-start p-6">
            <div className="mb-3 flex items-center gap-2 font-display text-lg font-bold text-ink">
              <BookOpen className="h-5 w-5 text-brand-ink" /> Learn the theory
            </div>
            <div className="space-y-1.5">
              {related.map((l) => (
                <Link key={l.id} to={`/lesson/${l.id}`} className="block rounded-xl px-3 py-2 text-sm font-semibold text-ink-soft hover:bg-surface-2 hover:text-ink">
                  {l.title}
                </Link>
              ))}
            </div>
          </div>
        )}
      </div>
      <ReportMistake kind="Lab" title={lab.title} id={lab.id} className="mt-8" />
    </div>
  );
}
