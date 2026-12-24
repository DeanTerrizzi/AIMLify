import { Link, useParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, CircleCheck, Clock, Code2, FileText, GraduationCap, Play } from 'lucide-react';
import { GoDeeper } from '@/components/GoDeeper';
import { Badge, NewBadge, ProgressRing } from '@/components/ui';
import { Icon } from '@/content/icons';
import { lessons, trackById } from '@/content';
import { examByTrack } from '@/content/exams';
import { readingsFor } from '@/content/readings';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { NotFound } from './NotFound';

/** Highest "added" version across lessons — lessons from the newest content drop get a NEW badge. */
const newestVersion = lessons.reduce((v, l) => (l.added.localeCompare(v, undefined, { numeric: true }) > 0 ? l.added : v), '0.1.0');

export function TrackPage() {
  const { trackId } = useParams();
  const track = trackId ? trackById[trackId] : undefined;
  const done = useProgress((s) => s.lessons);
  const examRecord = useProgress((s) => (trackId ? s.exams[trackId] : undefined));
  if (!track) return <NotFound />;
  const exam = examByTrack[track.id];
  const all = track.modules.flatMap((m) => m.lessons);
  const nextId = all.find((l) => !done[l.id])?.id;
  const completed = all.filter((l) => done[l.id]).length;

  return (
    <div>
      <Link to="/learn" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> All tracks
      </Link>
      <div className={cn('relative mb-8 overflow-hidden rounded-[28px] bg-gradient-to-br p-5 text-white shadow-xl sm:mb-10 sm:p-8', track.theme.gradient)}>
        <div className="absolute -top-16 -right-10 h-64 w-64 rounded-full bg-white/15 blur-md" />
        <div className="relative flex flex-wrap items-center gap-4 sm:gap-6">
          <div className="grid h-14 w-14 place-items-center rounded-2xl bg-white/20 backdrop-blur sm:h-20 sm:w-20 sm:rounded-3xl">
            <Icon name={track.icon} className="h-7 w-7 sm:h-10 sm:w-10" />
          </div>
          <div className="order-last min-w-0 basis-full sm:order-none sm:flex-1 sm:basis-auto">
            <div className="text-xs font-bold tracking-widest uppercase opacity-90">{track.level} track</div>
            <h1 className="font-display text-3xl font-bold sm:text-4xl">{track.title}</h1>
            <p className="mt-1 max-w-2xl opacity-90">{track.description}</p>
          </div>
          <ProgressRing value={all.length ? completed / all.length : 0} size={96} stroke={9} colors={['#ffffff', '#ffffff']} track="rgba(255,255,255,0.25)">
            <div className="text-center">
              <div className="font-display text-xl font-bold">{Math.round((completed / Math.max(1, all.length)) * 100)}%</div>
              <div className="text-[10px] opacity-85">complete</div>
            </div>
          </ProgressRing>
        </div>
      </div>

      <div className="relative space-y-8">
        <div className="absolute top-6 bottom-6 left-[27px] w-0.5 bg-gradient-to-b from-line-strong via-line to-transparent" aria-hidden="true" />
        {track.modules.map((m) => {
          const mDone = m.lessons.filter((l) => done[l.id]).length;
          const complete = mDone === m.lessons.length && m.lessons.length > 0;
          return (
            <section key={m.id} className="relative pl-[72px]">
              <div className={cn('absolute top-1 left-0 grid h-14 w-14 place-items-center rounded-2xl border-4 border-bg shadow-lg', complete ? 'bg-emerald-500 text-white' : cn('bg-gradient-to-br text-white', track.theme.gradient))}>
                {complete ? <CircleCheck className="h-7 w-7" /> : <Icon name={m.icon} className="h-6 w-6" />}
              </div>
              <div className="mb-3 flex flex-wrap items-baseline gap-x-3">
                <h2 className="font-display text-2xl font-bold text-ink">{m.title}</h2>
                <span className="text-sm text-faint tabular">
                  {mDone}/{m.lessons.length} lessons
                </span>
                <Link to={`/cheatsheet/${m.id}`} className="inline-flex items-center gap-1 text-sm font-semibold text-brand-ink hover:underline">
                  <FileText className="h-3.5 w-3.5" /> Cheat sheet
                </Link>
              </div>
              <p className="mb-4 max-w-2xl text-muted">{m.description}</p>
              <div className="grid grid-cols-1 gap-2.5">
                {m.lessons.map((l, i) => {
                  const isDone = Boolean(done[l.id]);
                  const isNext = l.id === nextId;
                  const isNew = newestVersion !== '0.1.0' && l.added === newestVersion && !isDone;
                  return (
                    <Link
                      key={l.id}
                      to={`/lesson/${l.id}`}
                      className={cn(
                        'group flex min-w-0 items-center gap-4 rounded-2xl border bg-surface p-4 transition-all hover:-translate-y-0.5 hover:border-line-strong',
                        isNext ? cn('border-transparent ring-2', track.theme.ring) : 'border-line',
                      )}
                    >
                      <div
                        className={cn(
                          'grid h-10 w-10 shrink-0 place-items-center rounded-full text-sm font-bold',
                          isDone ? 'bg-emerald-500 text-white' : isNext ? 'animate-pulse-ring bg-brand-gradient text-white' : 'bg-surface-2 text-muted',
                        )}
                      >
                        {isDone ? <CircleCheck className="h-5 w-5" /> : isNext ? <Play className="h-4 w-4 translate-x-px" fill="currentColor" /> : i + 1}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                          <span className="leading-snug font-semibold text-ink">{l.title}</span>
                          {isNew && <NewBadge />}
                        </div>
                        <div className="line-clamp-2 text-sm text-muted">{l.summary}</div>
                      </div>
                      <div className="hidden shrink-0 items-center gap-3 text-xs text-faint sm:flex">
                        {l.exerciseIds.length > 0 && (
                          <span className="inline-flex items-center gap-1" title="Coding exercises">
                            <Code2 className="h-3.5 w-3.5" /> {l.exerciseIds.length}
                          </span>
                        )}
                        <span className="inline-flex items-center gap-1">
                          <Clock className="h-3.5 w-3.5" /> {l.minutes}m
                        </span>
                        <Badge tone={isDone ? 'good' : 'brand'}>{isDone ? `${done[l.id].score}/${done[l.id].total}` : `+${l.xp} XP`}</Badge>
                      </div>
                    </Link>
                  );
                })}
              </div>
              <GoDeeper readings={readingsFor(m.id)} className="mt-3" />
            </section>
          );
        })}
      </div>
      {exam && (
        <Link to={`/exams/${track.id}`} className="card group mt-8 flex flex-wrap items-center gap-4 p-5 transition-colors hover:border-line-strong">
          <div className={cn('grid h-12 w-12 shrink-0 place-items-center rounded-2xl bg-gradient-to-br text-white', track.theme.gradient)}>
            <GraduationCap className="h-6 w-6" />
          </div>
          <div className="min-w-0 flex-1">
            <div className="font-display text-lg font-bold text-ink">{exam.title}</div>
            <div className="text-sm text-muted">
              {exam.minutes} minutes · {exam.questionCount} questions{exam.codingCount ? ' + a coding task' : ''} · pass at {exam.passPercent}%
              {examRecord ? ` · your best: ${examRecord.best}%${examRecord.passedAt ? ' (passed)' : ''}` : ''}
            </div>
          </div>
          <span className="inline-flex items-center gap-1 text-sm font-semibold text-brand-ink">
            {examRecord?.passedAt ? 'Retake' : 'Take the exam'} <ArrowRight className="h-4 w-4 transition-transform group-hover:translate-x-0.5" />
          </span>
        </Link>
      )}
    </div>
  );
}
