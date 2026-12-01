import { useMemo, useState } from 'react';
import { CircleCheck, CircleX, Eye, Lightbulb, Sparkles } from 'lucide-react';
import type { Choice, Question } from '@/content/types';
import { DEFAULT_TOLERANCE, isClose, tryEvaluate } from '@/lib/expr';
import { playSound } from '@/lib/fx';
import { cn, seededShuffle } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { InlineMarkdown, Markdown } from './Markdown';
import { Button } from './ui';

/** Present choices in a sensible order: numbers ascending, "all/none of the above" last, otherwise a stable shuffle. */
export function orderChoices(choices: Choice[], key: string): Choice[] {
  const numeric = choices.every((c) => tryEvaluate(c.text.replace(/\$/g, '')) !== null);
  if (numeric) return [...choices].sort((a, b) => (tryEvaluate(a.text.replace(/\$/g, '')) ?? 0) - (tryEvaluate(b.text.replace(/\$/g, '')) ?? 0));
  const tail = choices.filter((c) => /\b(of the above|of these)\b/i.test(c.text));
  const head = choices.filter((c) => !tail.includes(c));
  const binary = choices.length === 2 && choices.some((c) => /^(true|yes)$/i.test(c.text));
  if (binary) return [...choices].sort((a) => (/^(true|yes)$/i.test(a.text) ? -1 : 1));
  return [...seededShuffle(head, key), ...tail];
}

export function QuestionCard({ q, index, onAnswered }: { q: Question; index?: number; onAnswered?: (correct: boolean) => void }) {
  const record = useProgress((s) => s.quiz[q.id]);
  const answer = useProgress((s) => s.answerQuestion);
  const reveal = useProgress((s) => s.revealQuestion);
  const choices = useMemo(() => orderChoices(q.choices, q.id), [q]);
  const [selected, setSelected] = useState<number[]>([]);
  const [numeric, setNumeric] = useState('');
  const [feedback, setFeedback] = useState<null | 'right' | 'wrong'>(null);
  const [showHint, setShowHint] = useState(false);
  const [shake, setShake] = useState(0);

  const solved = record?.correct === true;
  const revealed = record?.revealed === true;
  const locked = solved || revealed;

  const check = () => {
    let correct = false;
    if (q.kind === 'numeric') {
      const v = tryEvaluate(numeric);
      if (v === null) return;
      correct = isClose(v, q.answer ?? NaN, q.tolerance ?? DEFAULT_TOLERANCE);
    } else {
      const want = choices.map((c, i) => (c.correct ? i : -1)).filter((i) => i >= 0);
      correct = want.length === selected.length && want.every((i) => selected.includes(i));
    }
    setFeedback(correct ? 'right' : 'wrong');
    playSound(correct ? 'correct' : 'wrong');
    if (!correct) setShake((n) => n + 1);
    answer(q.id, correct);
    onAnswered?.(correct);
  };

  const toggle = (i: number) => {
    if (locked) return;
    setFeedback(null);
    if (q.kind === 'multi') setSelected((s) => (s.includes(i) ? s.filter((x) => x !== i) : [...s, i]));
    else setSelected([i]);
  };

  const canCheck = q.kind === 'numeric' ? tryEvaluate(numeric) !== null : selected.length > 0;

  return (
    <div
      key={shake}
      className={cn(
        'rounded-2xl border bg-surface p-5 transition-colors',
        solved ? 'border-emerald-400/45' : revealed ? 'border-amber-400/40' : 'border-line',
        feedback === 'wrong' && 'animate-wiggle',
      )}
    >
      <div className="mb-4 flex gap-3">
        <div
          className={cn(
            'grid h-7 w-7 shrink-0 place-items-center rounded-lg text-xs font-bold',
            solved ? 'bg-emerald-500 text-white' : 'bg-violet-500/15 text-brand-ink',
          )}
        >
          {solved ? <CircleCheck className="h-4 w-4" /> : (index ?? 0) + 1}
        </div>
        <div className="min-w-0 flex-1 pt-0.5 font-medium text-ink">
          <Markdown small>{q.prompt}</Markdown>
          {q.kind === 'multi' && <div className="mt-1 text-xs font-semibold text-muted">Select all that apply.</div>}
        </div>
      </div>

      {q.kind === 'numeric' ? (
        <div className="flex flex-wrap items-center gap-3 pl-10">
          <input
            value={locked ? (record?.correct ? numeric || q.answerText || '' : q.answerText ?? '') : numeric}
            disabled={locked}
            onChange={(e) => {
              setNumeric(e.target.value);
              setFeedback(null);
            }}
            onKeyDown={(e) => e.key === 'Enter' && canCheck && check()}
            placeholder="Your answer (fractions like 1/6 are fine)"
            className="tabular w-72 rounded-xl border border-line bg-surface-2 px-3.5 py-2.5 font-mono text-sm text-ink outline-none placeholder:text-faint focus:border-brand"
          />
          {!locked && (
            <Button variant="primary" onClick={check} disabled={!canCheck}>
              Check
            </Button>
          )}
        </div>
      ) : (
        <div className="grid gap-2 pl-10">
          {choices.map((c, i) => {
            const isSel = selected.includes(i);
            const showRight = locked && c.correct;
            const showWrong = feedback === 'wrong' && isSel && !c.correct;
            return (
              <button
                key={i}
                type="button"
                disabled={locked}
                onClick={() => toggle(i)}
                className={cn(
                  'flex items-center gap-3 rounded-xl border px-3.5 py-2.5 text-left text-[0.95rem] transition-all',
                  showRight
                    ? 'border-emerald-400/60 bg-emerald-500/10 text-ink'
                    : showWrong
                      ? 'border-rose-400/60 bg-rose-500/10 text-ink'
                      : isSel
                        ? 'border-brand bg-violet-500/10 text-ink ring-2 ring-violet-400/25'
                        : 'border-line bg-surface-2/50 text-ink-soft hover:border-line-strong hover:bg-surface-2',
                  locked && !showRight && 'opacity-60',
                )}
              >
                <span
                  className={cn(
                    'grid h-5 w-5 shrink-0 place-items-center border-2 transition-colors',
                    q.kind === 'multi' ? 'rounded-md' : 'rounded-full',
                    showRight ? 'border-emerald-500 bg-emerald-500' : isSel ? 'border-brand bg-brand' : 'border-line-strong',
                  )}
                >
                  {(isSel || showRight) && <span className="h-1.5 w-1.5 rounded-full bg-white" />}
                </span>
                <InlineMarkdown className="min-w-0 flex-1">{c.text}</InlineMarkdown>
              </button>
            );
          })}
          {!locked && (
            <div className="mt-1 flex items-center gap-2">
              <Button variant="primary" onClick={check} disabled={!canCheck}>
                Check answer
              </Button>
            </div>
          )}
        </div>
      )}

      {!locked && (
        <div className="mt-3 flex flex-wrap items-center gap-2 pl-10">
          {q.hint && !showHint && (
            <Button size="sm" variant="ghost" onClick={() => setShowHint(true)}>
              <Lightbulb className="h-4 w-4" /> Hint
            </Button>
          )}
          {(record?.attempts ?? 0) > 0 && (
            <Button size="sm" variant="ghost" onClick={() => reveal(q.id)}>
              <Eye className="h-4 w-4" /> Show answer
            </Button>
          )}
        </div>
      )}
      {showHint && q.hint && !locked && (
        <div className="animate-rise mt-3 ml-10 rounded-xl border border-amber-400/30 bg-amber-500/[0.07] px-3.5 py-2.5">
          <Markdown small>{q.hint}</Markdown>
        </div>
      )}

      {feedback === 'wrong' && !locked && (
        <div className="animate-rise mt-3 ml-10 flex items-center gap-2 text-sm font-semibold text-bad-ink">
          <CircleX className="h-4.5 w-4.5" /> Not quite — give it another go.
        </div>
      )}

      {locked && (
        <div className={cn('animate-rise mt-4 ml-10 rounded-xl border px-4 py-3', solved ? 'border-emerald-400/30 bg-emerald-500/[0.07]' : 'border-amber-400/30 bg-amber-500/[0.07]')}>
          <div className={cn('mb-1 flex items-center gap-2 text-sm font-bold', solved ? 'text-good-ink' : 'text-amber-700 dark:text-amber-300')}>
            {solved ? (
              <>
                <Sparkles className="h-4 w-4" /> {record?.firstTry ? 'Correct — first try!' : 'Correct!'}
              </>
            ) : (
              <>
                <Eye className="h-4 w-4" /> Answer{q.kind === 'numeric' && q.answerText ? `: ${q.answerText}` : ''}
              </>
            )}
          </div>
          {q.explanation && <Markdown small>{q.explanation}</Markdown>}
        </div>
      )}
    </div>
  );
}

export function QuizBlock({ questions, startIndex = 0 }: { questions: Question[]; startIndex?: number }) {
  return (
    <div className="my-8" data-am="quiz">
      <div className="mb-3 flex items-center gap-2 text-sm font-bold tracking-wide text-brand-ink uppercase">
        <Sparkles className="h-4 w-4" /> Check your understanding
      </div>
      <div className="grid gap-4">
        {questions.map((q, i) => (
          <QuestionCard key={q.id} q={q} index={startIndex + i} />
        ))}
      </div>
    </div>
  );
}
