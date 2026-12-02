import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, Navigate, useParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, BookOpen, CircleCheck, CircleX, Code2, Flag, GraduationCap, ListChecks, LoaderCircle, Play, RotateCcw, Send, Timer } from 'lucide-react';
import { CodeEditor } from '@/components/CodeEditor';
import { PythonStatusPill } from '@/components/CodeExercise';
import { InlineMarkdown, Markdown } from '@/components/Markdown';
import { orderChoices } from '@/components/Quiz';
import { Badge, Button, Card, Modal, ProgressBar, SectionTitle } from '@/components/ui';
import { moduleById, trackById } from '@/content';
import { examByTrack, examQuestionById, type ExamDef, type ExamQuestion } from '@/content/exams';
import { Icon } from '@/content/icons';
import type { CodeExercise } from '@/content/types';
import { buildPaper, isAnswerCorrect, isAnswered, markPaper, type ExamAnswer, type ExamPaper } from '@/lib/exams';
import { celebrate, playSound } from '@/lib/fx';
import { python } from '@/lib/python';
import { cn } from '@/lib/util';
import { useExamSession, type ExamSession } from '@/store/examSession';
import { useProgress } from '@/store/progress';
import { formatClock } from './Exams';

function paperFor(exam: ExamDef, session: ExamSession): ExamPaper {
  const byId = examQuestionById(exam);
  const codeById = Object.fromEntries(exam.coding.map((c) => [c.id, c]));
  return {
    questions: session.questionIds.map((id) => byId[id]).filter(Boolean),
    coding: session.codingIds.map((id) => codeById[id]).filter(Boolean),
  };
}

export function ExamPage() {
  const { trackId = '' } = useParams();
  const exam = examByTrack[trackId];
  const session = useExamSession((s) => s.session);
  if (!exam) return <Navigate to="/exams" replace />;
  const here = session?.trackId === trackId ? session : null;
  if (here?.status === 'active') return <ExamRunner exam={exam} session={here} />;
  if (here?.status === 'review') return <ExamReview exam={exam} session={here} />;
  return <ExamIntro exam={exam} busyWith={session?.status === 'active' ? session.trackId : null} />;
}

/* ---------------------------------- Intro ---------------------------------- */

function ExamIntro({ exam, busyWith }: { exam: ExamDef; busyWith: string | null }) {
  const track = trackById[exam.trackId];
  const record = useProgress((s) => s.exams[exam.trackId]);
  const start = useExamSession((s) => s.start);
  const bank = exam.topics.reduce((n, t) => n + t.questions.length, 0);
  const begin = () => {
    const paper = buildPaper(exam, new Set(record?.seen ?? []), `${exam.trackId}:${Date.now()}`);
    start(
      exam.trackId,
      paper.questions.map((q) => q.id),
      paper.coding.map((c) => c.id),
      exam.minutes,
    );
    if (paper.coding.length) python.warmUp();
  };
  const rules = [
    { icon: <Timer className="h-5 w-5" />, title: `${exam.minutes} minutes`, body: 'The clock keeps running if you leave, like a real exam. When time is up, your answers are submitted.' },
    {
      icon: <ListChecks className="h-5 w-5" />,
      title: `${exam.questionCount} questions${exam.codingCount ? ` + ${exam.codingCount} coding task` : ''}`,
      body: exam.codingCount ? `Drawn from a ${bank}-question bank. The coding task is worth ${exam.codingPoints} questions and is checked by hidden tests.` : `Drawn from a ${bank}-question bank, covering ${exam.topics.length} topics.`,
    },
    { icon: <GraduationCap className="h-5 w-5" />, title: `Pass at ${exam.passPercent}%`, body: 'Retake whenever you like: questions you haven’t seen come first. Every answer is explained afterwards.' },
  ];
  return (
    <div className="mx-auto max-w-3xl">
      <Link to="/exams" className="mb-4 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> All exams
      </Link>
      <div className={cn('relative overflow-hidden rounded-3xl bg-gradient-to-br p-6 text-white shadow-xl sm:p-8', track.theme.gradient)}>
        <div className="absolute -top-16 -right-10 h-56 w-56 rounded-full bg-white/10" />
        <div className="relative flex items-center gap-4">
          <div className="grid h-14 w-14 shrink-0 place-items-center rounded-2xl bg-white/20 backdrop-blur">
            <Icon name={track.icon} className="h-7 w-7" />
          </div>
          <div>
            <div className="text-xs font-bold tracking-wide text-white/80 uppercase">{track.level} track</div>
            <h1 className="font-display text-3xl font-bold">{exam.title}</h1>
          </div>
        </div>
        {record && (
          <div className="relative mt-4 text-sm text-white/90">
            Best score {record.best}% · {record.attempts.length} attempt{record.attempts.length === 1 ? '' : 's'}
            {record.passedAt ? ` · passed ${new Date(record.passedAt).toLocaleDateString()}` : ''}
          </div>
        )}
      </div>
      <div className="mt-6">
        <Markdown>{exam.intro}</Markdown>
      </div>
      <div className="mt-6 grid gap-3 sm:grid-cols-3">
        {rules.map((r) => (
          <Card key={r.title} className="p-4">
            <div className="mb-2 text-brand-ink">{r.icon}</div>
            <div className="font-display font-bold text-ink">{r.title}</div>
            <p className="mt-1 text-sm text-muted">{r.body}</p>
          </Card>
        ))}
      </div>
      <SectionTitle className="mt-8">Topics</SectionTitle>
      <div className="flex flex-wrap gap-2">
        {exam.topics.map((t) => (
          <Badge key={t.id}>{t.title}</Badge>
        ))}
      </div>
      <div className="mt-8 flex flex-wrap items-center gap-3">
        {busyWith ? (
          <Link to={`/exams/${busyWith}`}>
            <Button variant="secondary">
              <Timer className="h-4 w-4" /> Finish your {trackById[busyWith]?.title} exam first
            </Button>
          </Link>
        ) : (
          <Button variant="primary" size="lg" onClick={begin}>
            <Play className="h-5 w-5" /> {record ? 'Start a new attempt' : 'Start the exam'}
          </Button>
        )}
        <span className="text-sm text-faint">Find a quiet {exam.minutes} minutes. Pen and paper help.</span>
      </div>
      {record && record.attempts.length > 0 && (
        <>
          <SectionTitle className="mt-10">Your attempts</SectionTitle>
          <div className="space-y-2">
            {[...record.attempts].reverse().slice(0, 5).map((a) => (
              <div key={a.at} className="flex items-center gap-3 rounded-xl border border-line bg-surface px-4 py-2.5 text-sm">
                {a.passed ? <CircleCheck className="h-4 w-4 text-good" /> : <CircleX className="h-4 w-4 text-faint" />}
                <span className="font-semibold text-ink tabular">{a.score}%</span>
                <span className="text-muted">{new Date(a.at).toLocaleString()}</span>
                <span className="ml-auto text-faint">{Math.round(a.seconds / 60)} min</span>
              </div>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

/* --------------------------------- Running --------------------------------- */

function useNow(intervalMs = 1000) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(t);
  }, [intervalMs]);
  return now;
}

function ExamRunner({ exam, session }: { exam: ExamDef; session: ExamSession }) {
  const paper = useMemo(() => paperFor(exam, session), [exam, session]);
  const store = useExamSession();
  const recordExam = useProgress((s) => s.recordExam);
  const now = useNow();
  const [confirm, setConfirm] = useState(false);
  const submitted = useRef(false);
  const items = [...paper.questions.map((q) => ({ kind: 'q' as const, q })), ...paper.coding.map((c) => ({ kind: 'code' as const, c }))];
  const index = Math.min(session.current, items.length - 1);
  const item = items[index];
  const answered = paper.questions.filter((q) => isAnswered(q, session.answers[q.id])).length;
  const unanswered = paper.questions.length - answered + paper.coding.filter((c) => !session.codePassed[c.id]).length;
  const left = session.deadline - now;

  const submit = useCallback(() => {
    if (submitted.current) return;
    submitted.current = true;
    const latest = useExamSession.getState().session ?? session;
    const mark = markPaper(exam, paper, latest.answers, latest.codePassed);
    const seconds = Math.round((Math.min(Date.now(), latest.deadline) - latest.startedAt) / 1000);
    recordExam(exam.trackId, { at: new Date().toISOString(), score: mark.score, points: mark.points, total: mark.total, passed: mark.passed, seconds, byTopic: mark.byTopic }, [...latest.questionIds, ...latest.codingIds]);
    store.finish(mark);
    if (mark.passed) celebrate('big');
    else playSound('complete');
  }, [exam, paper, recordExam, session, store]);

  // Time's up: hand the paper in, as a real exam would.
  useEffect(() => {
    if (left <= 0) submit();
  }, [left, submit]);

  return (
    <div className="mx-auto max-w-5xl">
      <div className="sticky top-0 z-10 -mx-4 mb-5 flex flex-wrap items-center gap-3 border-b border-line bg-bg/85 px-4 py-3 backdrop-blur sm:mx-0 sm:rounded-2xl sm:border sm:px-5">
        <div className="min-w-0">
          <div className="text-xs font-bold tracking-wide text-faint uppercase">Exam in progress</div>
          <div className="truncate font-display font-bold text-ink">{exam.title}</div>
        </div>
        <div className={cn('ml-auto flex items-center gap-1.5 rounded-xl px-3 py-1.5 font-mono text-lg font-bold tabular', left < 60_000 ? 'bg-rose-500/15 text-bad-ink' : left < 300_000 ? 'bg-amber-500/15 text-amber-600 dark:text-amber-300' : 'bg-surface-2 text-ink')} aria-label="Time left">
          <Timer className="h-4 w-4" /> {formatClock(left)}
        </div>
        <Button variant="primary" onClick={() => (unanswered ? setConfirm(true) : submit())}>
          <Send className="h-4 w-4" /> Submit
        </Button>
      </div>

      <div className="grid gap-5 lg:grid-cols-[220px_minmax(0,1fr)]">
        <div className="lg:sticky lg:top-24 lg:self-start">
          <div className="mb-2 text-xs font-semibold text-muted">
            {answered}/{paper.questions.length} answered{paper.coding.length ? ` · coding ${paper.coding.filter((c) => session.codePassed[c.id]).length}/${paper.coding.length}` : ''}
          </div>
          <div className="flex gap-1.5 overflow-x-auto pb-2 lg:grid lg:grid-cols-5 lg:overflow-visible">
            {items.map((it, i) => {
              const id = it.kind === 'q' ? it.q.id : it.c.id;
              const done = it.kind === 'q' ? isAnswered(it.q, session.answers[id]) : Boolean(session.codePassed[id]);
              const flagged = session.flagged.includes(id);
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => store.go(i)}
                  className={cn(
                    'relative grid h-9 min-w-9 shrink-0 place-items-center rounded-lg border text-xs font-bold tabular transition-colors',
                    i === index ? 'border-brand ring-2 ring-brand/40' : 'border-line',
                    done ? 'bg-brand/20 text-ink' : 'bg-surface text-muted hover:text-ink',
                  )}
                  aria-label={`${it.kind === 'q' ? `Question ${i + 1}` : 'Coding task'}${done ? ', answered' : ''}${flagged ? ', flagged' : ''}`}
                >
                  {it.kind === 'q' ? i + 1 : <Code2 className="h-4 w-4" />}
                  {flagged && <span className="absolute -top-1 -right-1 h-2.5 w-2.5 rounded-full bg-amber-400" />}
                </button>
              );
            })}
          </div>
        </div>

        <div className="min-w-0">
          {item?.kind === 'q' && (
            <Card className="p-5 sm:p-6">
              <div className="mb-3 flex items-center gap-2">
                <Badge tone="brand">Question {index + 1}</Badge>
                <span className="text-xs text-faint">{exam.topics.find((t) => t.id === item.q.topicId)?.title}</span>
                <Button size="sm" variant="ghost" className={cn('ml-auto', session.flagged.includes(item.q.id) && 'text-amber-500')} onClick={() => store.toggleFlag(item.q.id)}>
                  <Flag className="h-4 w-4" /> {session.flagged.includes(item.q.id) ? 'Flagged' : 'Flag for review'}
                </Button>
              </div>
              <ExamQuestionView q={item.q} answer={session.answers[item.q.id]} onChange={(a) => store.answer(item.q.id, a)} />
            </Card>
          )}
          {item?.kind === 'code' && <ExamCodeTask exercise={item.c} draft={session.codeDrafts[item.c.id]} passed={Boolean(session.codePassed[item.c.id])} onDraft={(code) => store.setDraft(item.c.id, code)} onResult={(ok) => store.passCode(item.c.id, ok)} points={exam.codingPoints} />}
          <div className="mt-4 flex items-center justify-between">
            <Button variant="ghost" onClick={() => store.go(index - 1)} disabled={index === 0}>
              <ArrowLeft className="h-4 w-4" /> Previous
            </Button>
            {index < items.length - 1 ? (
              <Button variant="secondary" onClick={() => store.go(index + 1)}>
                Next <ArrowRight className="h-4 w-4" />
              </Button>
            ) : (
              <Button variant="primary" onClick={() => (unanswered ? setConfirm(true) : submit())}>
                <Send className="h-4 w-4" /> Submit
              </Button>
            )}
          </div>
        </div>
      </div>

      <Modal open={confirm} onClose={() => setConfirm(false)} labelledBy="submit-title">
        <h2 id="submit-title" className="font-display text-xl font-bold text-ink">
          Submit with {unanswered} unfinished?
        </h2>
        <p className="mt-2 text-sm text-muted">Unanswered questions and unsolved coding tasks score zero. You have {formatClock(left)} left.</p>
        <div className="mt-5 flex justify-end gap-2">
          <Button variant="ghost" onClick={() => setConfirm(false)}>
            Keep going
          </Button>
          <Button
            variant="primary"
            onClick={() => {
              setConfirm(false);
              submit();
            }}
          >
            <Send className="h-4 w-4" /> Submit now
          </Button>
        </div>
      </Modal>
    </div>
  );
}

function ExamQuestionView({ q, answer, onChange, review }: { q: ExamQuestion; answer: ExamAnswer | undefined; onChange?: (a: ExamAnswer) => void; review?: boolean }) {
  const order = useMemo(
    () =>
      orderChoices(
        q.choices.map((c, i) => ({ ...c, text: c.text, i }) as typeof c & { i: number }),
        q.id,
      ) as Array<(typeof q.choices)[number] & { i: number }>,
    [q],
  );
  const selected = answer?.selected ?? [];
  return (
    <div>
      <div className="font-medium text-ink">
        <Markdown small>{q.prompt}</Markdown>
        {q.kind === 'multi' && <div className="mt-1 text-xs font-semibold text-muted">Select all that apply.</div>}
      </div>
      {q.kind === 'numeric' ? (
        <div className="mt-4">
          <input
            value={answer?.numeric ?? ''}
            disabled={review}
            onChange={(e) => onChange?.({ numeric: e.target.value })}
            placeholder="Your answer (fractions and expressions like 1/6 or 2^10 are fine)"
            className={cn('tabular w-full max-w-md rounded-xl border bg-surface-2 px-3.5 py-2.5 font-mono text-sm text-ink outline-none placeholder:text-faint focus:border-brand', review ? (isAnswerCorrect(q, answer) ? 'border-emerald-400/60' : 'border-rose-400/60') : 'border-line')}
          />
          {review && !isAnswerCorrect(q, answer) && (
            <div className="mt-2 text-sm text-muted">
              Correct answer: <span className="font-mono text-ink">{q.answerText}</span>
            </div>
          )}
        </div>
      ) : (
        <div className="mt-4 grid gap-2">
          {order.map((c) => {
            const isSel = selected.includes(c.i);
            const tone = review ? (c.correct ? 'border-emerald-400/60 bg-emerald-500/[0.08]' : isSel ? 'border-rose-400/60 bg-rose-500/[0.07]' : 'border-line') : isSel ? 'border-brand bg-brand/10' : 'border-line hover:border-line-strong';
            return (
              <button
                key={c.i}
                type="button"
                disabled={review}
                onClick={() => {
                  if (q.kind === 'multi') onChange?.({ selected: isSel ? selected.filter((x) => x !== c.i) : [...selected, c.i] });
                  else onChange?.({ selected: [c.i] });
                }}
                className={cn('flex items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left text-[0.95rem] transition-colors', tone)}
              >
                <span className={cn('grid h-5 w-5 shrink-0 place-items-center border-2', q.kind === 'multi' ? 'rounded-md' : 'rounded-full', isSel ? 'border-brand bg-brand' : 'border-line-strong')}>
                  {isSel && <span className={cn('bg-white', q.kind === 'multi' ? 'h-2 w-2 rounded-sm' : 'h-2 w-2 rounded-full')} />}
                </span>
                <span className="min-w-0 flex-1">
                  <InlineMarkdown>{c.text}</InlineMarkdown>
                </span>
                {review && c.correct && <CircleCheck className="h-4 w-4 shrink-0 text-good" />}
              </button>
            );
          })}
        </div>
      )}
      {review && q.explanation && (
        <div className="mt-3 rounded-xl border border-line bg-surface-2/60 px-4 py-3 text-sm">
          <Markdown small>{q.explanation}</Markdown>
        </div>
      )}
    </div>
  );
}

function ExamCodeTask({ exercise, draft, passed, onDraft, onResult, points }: { exercise: CodeExercise; draft: string | undefined; passed: boolean; onDraft: (code: string) => void; onResult: (ok: boolean) => void; points: number }) {
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const code = draft ?? exercise.starter;
  const run = async () => {
    setRunning(true);
    setMessage(null);
    const res = await python.run(code, { tests: exercise.tests, timeoutMs: 60_000 });
    setRunning(false);
    onResult(res.ok);
    setMessage(res.ok ? { ok: true, text: 'All hidden tests pass. These points are yours.' } : { ok: false, text: (res.error ?? 'A test failed.').split('\n').slice(-4).join('\n') });
    playSound(res.ok ? 'complete' : 'wrong');
  };
  return (
    <Card className="p-5 sm:p-6">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Badge tone="brand">
          <Code2 className="h-3.5 w-3.5" /> Coding task · {points} points
        </Badge>
        {passed && (
          <Badge tone="good">
            <CircleCheck className="h-3.5 w-3.5" /> Passed
          </Badge>
        )}
        <span className="ml-auto">
          <PythonStatusPill />
        </span>
      </div>
      <div className="font-display text-lg font-bold text-ink">{exercise.title}</div>
      <div className="mt-2 mb-4">
        <Markdown small>{exercise.prompt}</Markdown>
      </div>
      <CodeEditor value={code} onChange={onDraft} onRun={() => void run()} minHeight="220px" />
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button variant="primary" onClick={() => void run()} disabled={running}>
          {running ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />} Run the hidden tests
        </Button>
        <Button variant="ghost" size="sm" onClick={() => onDraft(exercise.starter)}>
          <RotateCcw className="h-4 w-4" /> Reset
        </Button>
        <span className="text-xs text-faint">No hints or solutions during the exam. Run the tests as often as you like.</span>
      </div>
      {message && <pre className={cn('mt-3 rounded-xl border px-4 py-3 font-mono text-xs whitespace-pre-wrap', message.ok ? 'border-emerald-400/40 bg-emerald-500/[0.08] text-good-ink' : 'border-rose-400/40 bg-rose-500/[0.07] text-ink-soft')}>{message.text}</pre>}
    </Card>
  );
}

/* --------------------------------- Review ---------------------------------- */

function ExamReview({ exam, session }: { exam: ExamDef; session: ExamSession }) {
  const paper = useMemo(() => paperFor(exam, session), [exam, session]);
  const clear = useExamSession((s) => s.clear);
  const mark = session.mark;
  const [onlyMistakes, setOnlyMistakes] = useState(false);
  if (!mark) return null;
  const topicTitle = (id: string) => (id === 'coding' ? 'Coding task' : (exam.topics.find((t) => t.id === id)?.title ?? id));
  const weak = Object.entries(mark.byTopic)
    .filter(([id, [got, of]]) => id !== 'coding' && of > 0 && got / of < 0.7)
    .map(([id]) => exam.topics.find((t) => t.id === id))
    .filter((t): t is NonNullable<typeof t> => Boolean(t));
  const minutes = Math.max(1, Math.round(((session.finishedAt ?? session.deadline) - session.startedAt) / 60_000));
  const shown = paper.questions.filter((q) => !onlyMistakes || !isAnswerCorrect(q, session.answers[q.id]));
  return (
    <div className="mx-auto max-w-3xl">
      <Link to="/exams" className="mb-4 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> All exams
      </Link>
      <div className={cn('rounded-3xl border p-6 sm:p-8', mark.passed ? 'border-emerald-400/40 bg-emerald-500/[0.08]' : 'border-line bg-surface')}>
        <div className="text-xs font-bold tracking-wide text-faint uppercase">{exam.title}</div>
        <div className="mt-1 flex flex-wrap items-end gap-x-4 gap-y-1">
          <div className={cn('font-display text-6xl font-bold tabular', mark.passed ? 'text-good-ink' : 'text-ink')}>{mark.score}%</div>
          <div className="pb-2 text-muted">
            {mark.points}/{mark.total} points · {minutes} min
          </div>
        </div>
        <div className="mt-2 text-lg font-semibold text-ink">{mark.passed ? 'Passed. Well done!' : `Not this time: the pass mark is ${exam.passPercent}%.`}</div>
        <p className="mt-1 text-sm text-muted">{mark.passed ? 'Your result counts towards your readiness scores. Retake any time to push your best score higher.' : 'Review the topics below, then retake: questions you haven’t seen come first.'}</p>
        <div className="mt-5 flex flex-wrap gap-2">
          <Button variant="primary" onClick={clear}>
            <RotateCcw className="h-4 w-4" /> {mark.passed ? 'Take it again' : 'Try again'}
          </Button>
          <Link to="/exams">
            <Button variant="secondary">All exams</Button>
          </Link>
        </div>
      </div>

      <SectionTitle className="mt-8">By topic</SectionTitle>
      <div className="space-y-2.5">
        {Object.entries(mark.byTopic).map(([id, [got, of]]) => (
          <div key={id}>
            <div className="mb-1 flex justify-between text-sm">
              <span className="text-ink">{topicTitle(id)}</span>
              <span className="text-muted tabular">
                {got}/{of}
              </span>
            </div>
            <ProgressBar value={of ? got / of : 0} barClassName={got / of >= 0.7 ? 'bg-emerald-500' : got / of >= 0.4 ? 'bg-amber-400' : 'bg-rose-400'} />
          </div>
        ))}
      </div>
      {weak.length > 0 && (
        <Card className="mt-5 p-5">
          <div className="mb-2 flex items-center gap-2 font-display font-bold text-ink">
            <BookOpen className="h-5 w-5 text-brand-ink" /> Review these modules
          </div>
          <div className="flex flex-wrap gap-2">
            {weak.map((t) => {
              const mod = moduleById[t.moduleId];
              return (
                <Link key={t.id} to={mod?.lessons[0] ? `/lesson/${mod.lessons[0].id}` : `/learn/${exam.trackId}`} className="rounded-full border border-line bg-surface px-3 py-1.5 text-sm font-semibold text-brand-ink hover:border-brand/50">
                  {mod?.title ?? t.title}
                </Link>
              );
            })}
          </div>
        </Card>
      )}

      <SectionTitle className="mt-8" right={<Button size="sm" variant="ghost" onClick={() => setOnlyMistakes((v) => !v)}>{onlyMistakes ? 'Show all' : 'Only my mistakes'}</Button>}>
        Every question, explained
      </SectionTitle>
      <div className="space-y-3">
        {shown.map((q) => {
          const right = isAnswerCorrect(q, session.answers[q.id]);
          return (
            <Card key={q.id} className={cn('p-5', right ? '' : 'border-rose-400/40')}>
              <div className="mb-2 flex items-center gap-2 text-xs">
                {right ? <CircleCheck className="h-4 w-4 text-good" /> : <CircleX className="h-4 w-4 text-bad" />}
                <span className="font-semibold text-muted">Question {paper.questions.indexOf(q) + 1}</span>
                <span className="text-faint">· {topicTitle(q.topicId)}</span>
                {!isAnswered(q, session.answers[q.id]) && <Badge>not answered</Badge>}
              </div>
              <ExamQuestionView q={q} answer={session.answers[q.id]} review />
            </Card>
          );
        })}
        {paper.coding.map((c) => (
          <Card key={c.id} className="p-5">
            <div className="mb-2 flex items-center gap-2 text-sm">
              {session.codePassed[c.id] ? <CircleCheck className="h-4 w-4 text-good" /> : <CircleX className="h-4 w-4 text-bad" />}
              <span className="font-display font-bold text-ink">Coding task: {c.title}</span>
            </div>
            <div className="mb-2 text-sm text-muted">A reference solution (yours may differ and still be right):</div>
            <CodeEditor value={c.solution} readOnly minHeight="80px" />
          </Card>
        ))}
      </div>
    </div>
  );
}
