import { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, BookOpen, Bot, CircleCheck, CircleX, Eye, Lightbulb, ThumbsDown, ThumbsUp } from 'lucide-react';
import { CodeExercise } from '@/components/CodeExercise';
import { InlineMarkdown, Markdown } from '@/components/Markdown';
import { orderChoices } from '@/components/Quiz';
import { ReportMistake } from '@/components/ReportMistake';
import { Badge, Button, DifficultyBadge } from '@/components/ui';
import { PROBLEM_TOPICS } from '@/content/curriculum';
import { problemById, problems } from '@/content';
import { AnswerInput } from '@/components/AnswerInput';
import { DEFAULT_TOLERANCE, isClose, tryEvaluate } from '@/lib/expr';
import { playSound, celebrate } from '@/lib/fx';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { NotFound } from './NotFound';

export function ProblemPage() {
  const { problemId } = useParams();
  const [params] = useSearchParams();
  const topicFilter = params.get('topic');
  const navigate = useNavigate();
  const p = problemId ? problemById[problemId] : undefined;
  const rec = useProgress((s) => (problemId ? s.problems[problemId] : undefined));
  const attempt = useProgress((s) => s.attemptProblem);
  const takeHint = useProgress((s) => s.takeHint);
  const reveal = useProgress((s) => s.revealProblem);
  const selfGrade = useProgress((s) => s.selfGradeProblem);
  const [input, setInput] = useState('');
  const [selected, setSelected] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<'right' | 'wrong' | null>(null);
  const [hintsShown, setHintsShown] = useState(0);
  const [openRevealed, setOpenRevealed] = useState(false);

  useEffect(() => {
    setInput('');
    setSelected(null);
    setFeedback(null);
    setHintsShown(0);
    setOpenRevealed(false);
  }, [problemId]);

  const choices = useMemo(() => (p ? orderChoices(p.choices, p.id) : []), [p]);
  if (!p) return <NotFound />;

  const list = topicFilter ? problems.filter((x) => x.topic === topicFilter) : problems;
  const idx = list.findIndex((x) => x.id === p.id);
  const prev = idx > 0 ? list[idx - 1] : undefined;
  const next = idx >= 0 && idx < list.length - 1 ? list[idx + 1] : undefined;
  const solved = rec?.status === 'solved';
  const revealed = rec?.status === 'revealed';
  const showSolution = solved || revealed || openRevealed;
  const topic = PROBLEM_TOPICS.find((t) => t.id === p.topic);
  const suffix = topicFilter ? `?topic=${topicFilter}` : '';

  const submit = () => {
    let correct = false;
    if (p.kind === 'numeric') {
      const v = tryEvaluate(input);
      if (v === null) return;
      correct = isClose(v, p.answer ?? NaN, p.tolerance ?? DEFAULT_TOLERANCE);
    } else if (p.kind === 'choice') {
      if (selected === null) return;
      correct = choices[selected].correct;
    }
    setFeedback(correct ? 'right' : 'wrong');
    playSound(correct ? 'correct' : 'wrong');
    if (correct && !solved) celebrate('small');
    attempt(p.id, correct);
  };

  const showHint = () => {
    if (hintsShown < p.hints.length) {
      setHintsShown((h) => h + 1);
      if (!solved) takeHint(p.id);
    }
  };

  return (
    <div className="mx-auto max-w-[860px]">
      <Link to={`/practice${suffix}`} className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Practice Arena
      </Link>

      <div className="mb-2 flex flex-wrap items-center gap-2">
        <DifficultyBadge level={p.difficulty} />
        <Badge>{topic?.title ?? p.topic}</Badge>
        {p.tags.map((t) => (
          <Badge key={t}>{t}</Badge>
        ))}
        {p.source && <Badge tone="info">{p.source}</Badge>}
        <span className="ml-auto text-sm font-semibold text-brand-ink">+{p.xp} XP</span>
      </div>
      <h1 className="font-display text-[1.75rem] leading-tight font-bold tracking-tight break-words text-ink sm:text-4xl">{p.title}</h1>

      <div className="card mt-6 p-6">
        <Markdown>{p.prompt}</Markdown>

        {p.kind === 'code' && p.assisted && <AssistedBanner />}
        {p.kind === 'code' && p.exercise && <CodeExercise key={p.id} exercise={p.exercise} compactHeader onPass={() => attempt(p.id, true)} />}

        {p.kind === 'numeric' && (
          <div className="mt-5">
            <AnswerInput
              value={solved && !input ? (p.answerText ?? '') : input}
              disabled={solved}
              onChange={(e) => {
                setInput(e.target.value);
                setFeedback(null);
              }}
              onKeyDown={(e) => e.key === 'Enter' && submit()}
              hint={solved ? null : undefined}
              className="px-4 py-3"
              action={
                !solved && (
                  <Button variant="primary" size="lg" onClick={submit} disabled={tryEvaluate(input) === null}>
                    Submit
                  </Button>
                )
              }
            />
          </div>
        )}

        {p.kind === 'choice' && (
          <div className="mt-5 grid gap-2">
            {choices.map((c, i) => (
              <button
                key={i}
                type="button"
                disabled={solved}
                onClick={() => {
                  setSelected(i);
                  setFeedback(null);
                }}
                className={cn(
                  'flex items-center gap-3 rounded-xl border px-4 py-3 text-left transition-all',
                  solved && c.correct ? 'border-emerald-400/60 bg-emerald-500/10' : selected === i ? (feedback === 'wrong' ? 'border-rose-400/60 bg-rose-500/10' : 'border-brand bg-brand/10') : 'border-line bg-surface-2/50 hover:border-line-strong',
                )}
              >
                <span className={cn('h-4 w-4 shrink-0 rounded-full border-2', selected === i || (solved && c.correct) ? 'border-brand bg-brand' : 'border-line-strong')} />
                <InlineMarkdown>{c.text}</InlineMarkdown>
              </button>
            ))}
            {!solved && (
              <div>
                <Button variant="primary" onClick={submit} disabled={selected === null}>
                  Submit
                </Button>
              </div>
            )}
          </div>
        )}

        {p.kind === 'open' && !showSolution && (
          <div className="mt-5 rounded-2xl border border-dashed border-line-strong p-4 text-sm text-muted">
            Work it out on paper (or out loud, like in an interview). When you’re ready, reveal the solution and grade yourself honestly.
            <div className="mt-3">
              <Button variant="primary" onClick={() => setOpenRevealed(true)}>
                <Eye className="h-4 w-4" /> Reveal solution
              </Button>
            </div>
          </div>
        )}

        {feedback === 'right' && (
          <div className="animate-rise mt-4 flex items-center gap-2 rounded-xl border border-emerald-400/40 bg-emerald-500/10 px-4 py-3 font-semibold text-good-ink">
            <CircleCheck className="h-5 w-5" /> Correct! {rec?.xp ? `+${rec.xp} XP` : ''}
          </div>
        )}
        {feedback === 'wrong' && (
          <div className="animate-rise mt-4 flex items-center gap-2 rounded-xl border border-rose-400/40 bg-rose-500/10 px-4 py-3 font-semibold text-bad-ink">
            <CircleX className="h-5 w-5" /> Not quite. {p.hints.length > hintsShown ? 'Want a hint?' : 'Try again or reveal the solution.'}
          </div>
        )}
        {solved && !feedback && (
          <div className="mt-4 flex items-center gap-2 text-sm font-semibold text-good-ink">
            <CircleCheck className="h-4 w-4" /> Solved
          </div>
        )}

        {p.hints.slice(0, hintsShown).map((h, i) => (
          <div key={i} className="animate-rise mt-4 rounded-xl border border-amber-400/30 bg-amber-500/[0.07] px-4 py-3">
            <div className="mb-1 text-xs font-bold text-amber-700 uppercase dark:text-amber-300">Hint {i + 1}</div>
            <Markdown small>{h}</Markdown>
          </div>
        ))}

        <div className="mt-5 flex flex-wrap gap-2 border-t border-line pt-4">
          {p.hints.length > hintsShown && (
            <Button variant="secondary" onClick={showHint}>
              <Lightbulb className="h-4 w-4" /> Hint {hintsShown + 1}/{p.hints.length} {!solved && <span className="text-xs text-faint">(−30% XP)</span>}
            </Button>
          )}
          {!showSolution && p.kind !== 'open' && (
            <Button variant="ghost" onClick={() => reveal(p.id)}>
              <Eye className="h-4 w-4" /> Show solution
            </Button>
          )}
        </div>
      </div>

      {showSolution && (
        <div className="card animate-rise mt-6 p-6">
          <div className="mb-3 flex flex-wrap items-center gap-2 font-display text-xl font-bold text-ink">
            <BookOpen className="h-5 w-5 text-brand-ink" /> Solution
            {p.answerText && (
              <Badge tone="good" wrap>
                Answer: {p.answerText}
              </Badge>
            )}
          </div>
          <Markdown>{p.solution}</Markdown>
          {p.kind === 'open' && !solved && !revealed && (
            <div className="mt-5 flex flex-wrap items-center gap-3 rounded-2xl bg-surface-2 p-4">
              <span className="text-sm font-semibold text-ink">Did you get it?</span>
              <Button variant="success" onClick={() => { selfGrade(p.id, true); playSound('correct'); celebrate('small'); }}>
                <ThumbsUp className="h-4 w-4" /> Yes, I solved it
              </Button>
              <Button variant="secondary" onClick={() => selfGrade(p.id, false)}>
                <ThumbsDown className="h-4 w-4" /> Not this time
              </Button>
            </div>
          )}
        </div>
      )}

      <div className="mt-6 flex items-center justify-between">
        {prev ? (
          <Button variant="ghost" onClick={() => navigate(`/practice/${prev.id}${suffix}`)}>
            <ArrowLeft className="h-4 w-4" /> Previous
          </Button>
        ) : (
          <span />
        )}
        {next && (
          <Button variant="secondary" onClick={() => navigate(`/practice/${next.id}${suffix}`)}>
            Next problem <ArrowRight className="h-4 w-4" />
          </Button>
        )}
      </div>
      <ReportMistake kind="Problem" title={p.title} id={p.id} className="mt-8" />
    </div>
  );
}

/** Shown above AI-assisted problems, whose starter code is an assistant's buggy draft. */
export function AssistedBanner() {
  return (
    <div className="mt-6 flex items-start gap-3 rounded-2xl border border-violet-400/40 bg-violet-500/[0.07] px-4 py-3 text-sm">
      <Bot className="mt-0.5 h-5 w-5 shrink-0 text-violet-500" />
      <div>
        <div className="font-bold text-ink">AI-assisted round</div>
        <div className="text-muted">An AI assistant wrote the code below. It runs and looks plausible, but it has bugs. Read it critically, test the edge cases, and fix it until the hidden tests pass: the same skills interviews that allow AI tools now check.</div>
      </div>
    </div>
  );
}
