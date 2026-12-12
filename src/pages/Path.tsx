import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, CircleCheck, CircleHelp, Clock, Compass, GraduationCap, Route, RotateCcw, Sparkles } from 'lucide-react';
import { Markdown } from '@/components/Markdown';
import { Mascot, SpeechBubble } from '@/components/Mascot';
import { Badge, Button, Card, PageHeader, ProgressBar } from '@/components/ui';
import { moduleById, tracks } from '@/content';
import { examByTrack } from '@/content/exams';
import { Icon } from '@/content/icons';
import { ADVANCED_START, PLACEMENT, placementBand } from '@/content/placement';
import { seededShuffle, cn } from '@/lib/util';
import { useProgress, type Role } from '@/store/progress';

/** The module a placement result points to, falling back to the next module that exists. */
export function placementStart(band: number, role: Role): { module: string; blurb: string } {
  if (band < PLACEMENT.length) return { module: PLACEMENT[band].startModule, blurb: PLACEMENT[band].startBlurb };
  return ADVANCED_START[role] ?? ADVANCED_START.curious;
}

function firstLessonOf(moduleId: string): string | undefined {
  return moduleById[moduleId]?.lessons[0]?.id;
}

function PlacementQuiz({ onDone }: { onDone: () => void }) {
  const role = useProgress((s) => s.profile.role);
  const recordPlacement = useProgress((s) => s.recordPlacement);
  const questions = useMemo(() => PLACEMENT.flatMap((b, bi) => b.questions.map((q) => ({ ...q, band: bi, order: seededShuffle(q.choices.map((c, i) => ({ c, i })), q.id) }))), []);
  const [index, setIndex] = useState(0);
  const [answers, setAnswers] = useState<Record<string, number | null>>({});
  const q = questions[index];

  const answer = (choice: number | null) => {
    const next = { ...answers, [q.id]: choice };
    setAnswers(next);
    if (index + 1 < questions.length) {
      setIndex(index + 1);
      return;
    }
    const byBand = PLACEMENT.map((_, bi) => questions.filter((x) => x.band === bi && next[x.id] === 0).length);
    const band = placementBand(byBand);
    const correct = byBand.reduce((a, b) => a + b, 0);
    recordPlacement({ correct, total: questions.length, band, startModule: placementStart(band, role).module });
    onDone();
  };

  return (
    <Card className="p-5 sm:p-6">
      <div className="mb-3 flex items-center gap-2">
        <Badge tone="brand">
          Question {index + 1} of {questions.length}
        </Badge>
        <span className="text-xs text-faint">{PLACEMENT[q.band].title}</span>
      </div>
      <ProgressBar value={index / questions.length} className="mb-4" />
      <div className="font-medium text-ink">
        <Markdown small>{q.prompt}</Markdown>
      </div>
      <div className="mt-4 grid gap-2">
        {q.order.map(({ c, i }) => (
          <button key={i} type="button" onClick={() => answer(i)} className="rounded-xl border border-line px-3.5 py-2.5 text-left text-[0.95rem] text-ink transition-colors hover:border-brand hover:bg-brand/5">
            <Markdown small>{c}</Markdown>
          </button>
        ))}
        <button type="button" onClick={() => answer(null)} className="inline-flex items-center gap-2 rounded-xl border border-dashed border-line-strong px-3.5 py-2.5 text-left text-sm text-muted hover:text-ink">
          <CircleHelp className="h-4 w-4" /> I don’t know this yet
        </button>
      </div>
      <p className="mt-3 text-xs text-faint">No scores or XP ride on this: answer honestly so the suggestion fits you.</p>
    </Card>
  );
}

export function Path() {
  const done = useProgress((s) => s.lessons);
  const exams = useProgress((s) => s.exams);
  const placement = useProgress((s) => s.placement);
  const role = useProgress((s) => s.profile.role);
  const [quizOpen, setQuizOpen] = useState(false);
  const start = placement ? moduleById[placement.startModule] : undefined;
  const startLesson = start ? (start.lessons.find((l) => !done[l.id]) ?? start.lessons[0]) : undefined;
  const totalHours = Math.round(tracks.reduce((n, t) => n + t.modules.reduce((m, mod) => m + mod.lessons.reduce((k, l) => k + l.minutes, 0), 0), 0) / 60);

  return (
    <div className="mx-auto max-w-5xl">
      <PageHeader
        eyebrow="Your path"
        title="From zero to PhD"
        subtitle={`${tracks.length} tracks take you from your first line of maths and code to research-level depth, about ${totalHours} hours of lessons plus labs, projects and practice. Start wherever you are: nothing stops you skipping ahead.`}
        icon={<Route className="h-7 w-7" />}
      />

      <div className="mb-8">
        {quizOpen ? (
          <PlacementQuiz onDone={() => setQuizOpen(false)} />
        ) : placement && start ? (
          <Card className="flex flex-wrap items-center gap-4 p-5 sm:p-6">
            <Mascot size={72} mood="happy" />
            <div className="min-w-0 flex-1 basis-64">
              <div className="text-xs font-bold tracking-wide text-faint uppercase">Your suggested start</div>
              <div className="font-display text-xl font-bold text-ink">{start.title}</div>
              <p className="text-sm text-muted">
                {placementStart(placement.band, role).blurb} (Placement quiz: {placement.correct}/{placement.total} on {new Date(placement.at).toLocaleDateString()}.)
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {startLesson && (
                <Link to={`/lesson/${startLesson.id}`}>
                  <Button variant="primary">
                    Start here <ArrowRight className="h-4 w-4" />
                  </Button>
                </Link>
              )}
              <Button variant="ghost" onClick={() => setQuizOpen(true)}>
                <RotateCcw className="h-4 w-4" /> Retake quiz
              </Button>
            </div>
          </Card>
        ) : (
          <Card className="flex flex-wrap items-center gap-4 p-5 sm:p-6">
            <Mascot size={72} mood="think" />
            <div className="min-w-0 flex-1 basis-64">
              <div className="font-display text-xl font-bold text-ink">Not sure where to start?</div>
              <p className="text-sm text-muted">Twelve quick questions, from “what is log₂ 8?” to “what does LoRA train?”, suggest the right first module. About four minutes.</p>
            </div>
            <Button variant="primary" onClick={() => setQuizOpen(true)}>
              <Compass className="h-4 w-4" /> Find my starting point
            </Button>
          </Card>
        )}
      </div>

      <div className="relative">
        <div className="absolute top-8 bottom-8 left-[27px] w-0.5 bg-gradient-to-b from-line-strong via-line to-transparent" aria-hidden="true" />
        <ol className="space-y-5">
        {tracks.map((t, i) => {
          const all = t.modules.flatMap((m) => m.lessons);
          const completed = all.filter((l) => done[l.id]).length;
          const hours = Math.round(all.reduce((n, l) => n + l.minutes, 0) / 60);
          const next = all.find((l) => !done[l.id]);
          const exam = examByTrack[t.id];
          const passed = Boolean(exams[t.id]?.passedAt);
          const finished = all.length > 0 && completed === all.length;
          return (
            <li key={t.id} className="relative pl-[72px]">
              <div className={cn('absolute top-2 left-0 grid h-14 w-14 place-items-center rounded-2xl border-4 border-bg text-white shadow-lg', finished ? 'bg-emerald-500' : cn('bg-gradient-to-br', t.theme.gradient))}>
                {finished ? <CircleCheck className="h-7 w-7" /> : <Icon name={t.icon} className="h-6 w-6" />}
              </div>
              <Card className="p-5">
                <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                  <span className={cn('text-xs font-bold tracking-widest uppercase', t.theme.text)}>
                    Stage {i + 1} · {t.level}
                  </span>
                  <span className="inline-flex items-center gap-1 text-xs text-faint">
                    <Clock className="h-3.5 w-3.5" /> ~{hours} h · {all.length} lessons
                  </span>
                  {passed && (
                    <Badge tone="good">
                      <GraduationCap className="h-3.5 w-3.5" /> Exam passed
                    </Badge>
                  )}
                </div>
                <h2 className="mt-1 font-display text-2xl font-bold text-ink">{t.title}</h2>
                <p className="mt-1 text-sm text-ink-soft">
                  <Sparkles className="mr-1 inline h-3.5 w-3.5 text-amber-500" />
                  {t.outcome}
                </p>
                <div className="mt-3 flex flex-wrap gap-1.5">
                  {t.modules.map((m) => {
                    const mDone = m.lessons.length > 0 && m.lessons.every((l) => done[l.id]);
                    const first = firstLessonOf(m.id);
                    return (
                      <Link key={m.id} to={first ? `/lesson/${first}` : `/learn/${t.id}`} className={cn('inline-flex items-center gap-1 rounded-full border px-2.5 py-1 text-xs transition-colors', mDone ? 'border-emerald-400/40 text-ink' : 'border-line bg-surface-2 text-ink-soft hover:border-line-strong')}>
                        {mDone ? <CircleCheck className="h-3 w-3 text-good" /> : <Icon name={m.icon} className="h-3 w-3" />} {m.title}
                      </Link>
                    );
                  })}
                </div>
                <div className="mt-4 flex flex-wrap items-center gap-4">
                  <div className="min-w-40 flex-1">
                    <ProgressBar value={all.length ? completed / all.length : 0} />
                    <div className="mt-1 text-xs text-muted tabular">
                      {completed} of {all.length} lessons{exam ? ` · exam: ${exams[t.id] ? `best ${exams[t.id].best}%` : 'not taken'}` : ''}
                    </div>
                  </div>
                  <Link to={next ? `/lesson/${next.id}` : `/learn/${t.id}`}>
                    <Button variant={completed ? 'secondary' : 'outline'} size="sm">
                      {completed === 0 ? 'Start' : next ? 'Continue' : 'Review'} <ArrowRight className="h-4 w-4" />
                    </Button>
                  </Link>
                </div>
              </Card>
            </li>
          );
        })}
        </ol>
      </div>

      <div className="mt-8 flex items-start gap-3">
        <Mascot size={64} mood="think" />
        <SpeechBubble>No app can hand you a PhD or a job. What it can do is make sure that when you sit the interview or the qualifying exam, you have already done the work. One lesson at a time.</SpeechBubble>
      </div>
    </div>
  );
}
