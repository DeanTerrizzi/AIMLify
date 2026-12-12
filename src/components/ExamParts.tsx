/** Building blocks shared by timed sessions: track exams, coding rounds and interview loops. */
import { useEffect, useMemo, useState, type ReactNode } from 'react';
import { CircleCheck, Code2, LoaderCircle, Play, RotateCcw, Timer } from 'lucide-react';
import { CodeEditor } from '@/components/CodeEditor';
import { PythonStatusPill } from '@/components/CodeExercise';
import { InlineMarkdown, Markdown } from '@/components/Markdown';
import { orderChoices } from '@/components/Quiz';
import { Badge, Button, Card } from '@/components/ui';
import type { ExamQuestion } from '@/content/exams';
import type { CodeExercise } from '@/content/types';
import { isAnswerCorrect, type ExamAnswer } from '@/lib/exams';
import { formatClock } from '@/lib/format';
import { playSound } from '@/lib/fx';
import { python } from '@/lib/python';
import { cn } from '@/lib/util';

export function useNow(intervalMs = 1000) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(t);
  }, [intervalMs]);
  return now;
}

/** The countdown chip: calm, then amber under five minutes, red under one. */
export function ClockPill({ left, label = 'Time left' }: { left: number; label?: string }) {
  return (
    <div className={cn('flex items-center gap-1.5 rounded-xl px-3 py-1.5 font-mono text-lg font-bold tabular', left < 60_000 ? 'bg-rose-500/15 text-bad-ink' : left < 300_000 ? 'bg-amber-500/15 text-amber-600 dark:text-amber-300' : 'bg-surface-2 text-ink')} aria-label={label}>
      <Timer className="h-4 w-4" /> {formatClock(left)}
    </div>
  );
}

export function ExamQuestionView({ q, answer, onChange, review }: { q: ExamQuestion; answer: ExamAnswer | undefined; onChange?: (a: ExamAnswer) => void; review?: boolean }) {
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

export function ExamCodeTask({
  exercise,
  draft,
  passed,
  onDraft,
  onResult,
  points,
  label,
  prompt,
  banner,
  note = 'No hints or solutions during the exam. Run the tests as often as you like.',
  passText = 'All hidden tests pass. These points are yours.',
}: {
  exercise: CodeExercise;
  draft: string | undefined;
  passed: boolean;
  onDraft: (code: string) => void;
  onResult: (ok: boolean) => void;
  points?: number;
  /** Badge text; defaults to "Coding task · N points". */
  label?: string;
  /** Problem statement when it lives outside the exercise (coding problems keep theirs on the problem). */
  prompt?: string;
  banner?: ReactNode;
  note?: string;
  passText?: string;
}) {
  const [running, setRunning] = useState(false);
  const [message, setMessage] = useState<{ ok: boolean; text: string } | null>(null);
  const code = draft ?? exercise.starter;
  // A different task (same component instance) starts without the last task's verdict.
  useEffect(() => setMessage(null), [exercise.id]);
  const run = async () => {
    setRunning(true);
    setMessage(null);
    const res = await python.run(code, { tests: exercise.tests, timeoutMs: 60_000 });
    setRunning(false);
    onResult(res.ok);
    setMessage(res.ok ? { ok: true, text: passText } : { ok: false, text: (res.error ?? 'A test failed.').split('\n').slice(-4).join('\n') });
    playSound(res.ok ? 'complete' : 'wrong');
  };
  return (
    <Card className="p-5 sm:p-6">
      <div className="mb-3 flex flex-wrap items-center gap-2">
        <Badge tone="brand">
          <Code2 className="h-3.5 w-3.5" /> {label ?? `Coding task · ${points ?? 1} points`}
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
        <Markdown small>{prompt ?? exercise.prompt}</Markdown>
      </div>
      {banner}
      <CodeEditor value={code} onChange={onDraft} onRun={() => void run()} minHeight="220px" />
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button variant="primary" onClick={() => void run()} disabled={running}>
          {running ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />} Run the hidden tests
        </Button>
        <Button variant="ghost" size="sm" onClick={() => onDraft(exercise.starter)}>
          <RotateCcw className="h-4 w-4" /> Reset
        </Button>
        <span className="text-xs text-faint">{note}</span>
      </div>
      {message && <pre className={cn('mt-3 rounded-xl border px-4 py-3 font-mono text-xs whitespace-pre-wrap', message.ok ? 'border-emerald-400/40 bg-emerald-500/[0.08] text-good-ink' : 'border-rose-400/40 bg-rose-500/[0.07] text-ink-soft')}>{message.text}</pre>}
    </Card>
  );
}
