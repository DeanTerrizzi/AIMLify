import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { ArrowLeft, ArrowRight, BookOpen, CircleCheck, Code2, Flag, ListChecks, Mic, Presentation, RotateCcw, Square, SquareCheckBig, Users, Workflow } from 'lucide-react';
import { ClockPill, ExamCodeTask, ExamQuestionView, useNow } from '@/components/ExamParts';
import { Markdown } from '@/components/Markdown';
import { Mascot, SpeechBubble } from '@/components/Mascot';
import { Badge, Button, Card, PageHeader, ProgressBar, SectionTitle } from '@/components/ui';
import { lessonById, problemById, problems } from '@/content';
import { BEHAVIOURAL_PROMPTS, LOOPS, loopByRole, RESEARCH_PROMPTS, RUBRICS, TALK_PROMPTS, type LoopDef, type LoopRound, type Prompt } from '@/content/loops';
import { isAnswerCorrect } from '@/lib/exams';
import { celebrate, playSound } from '@/lib/fx';
import { drawFresh, drawSlots, gradableIn, loopScore, loopSignal, openIn, problemAsQuestion } from '@/lib/rounds';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { useLoopSession, type LoopRoundState, type LoopSession } from '@/store/loopSession';
import { AssistedBanner } from './ProblemPage';

const KIND_ICON: Record<LoopRound['kind'], typeof Code2> = { coding: Code2, quiz: ListChecks, design: Workflow, behavioural: Users, talk: Presentation };
const PROMPTS: Record<string, Prompt> = Object.fromEntries([...BEHAVIOURAL_PROMPTS, ...RESEARCH_PROMPTS, ...TALK_PROMPTS].map((p) => [p.id, p]));

function rubricFor(kind: LoopRound['kind']): string[] {
  return kind === 'design' ? RUBRICS.design : kind === 'talk' ? RUBRICS.talk : RUBRICS.behavioural;
}

/** Round score, 0–100, from what the session holds. */
export function scoreRound(def: LoopRound, r: LoopRoundState): number {
  if (def.kind === 'coding') return r.problemIds.length ? Math.round((100 * r.problemIds.filter((id) => r.passed[id]).length) / r.problemIds.length) : 0;
  if (def.kind === 'quiz') {
    const qs = r.problemIds.map((id) => problemById[id]).filter(Boolean);
    return qs.length ? Math.round((100 * qs.filter((p) => isAnswerCorrect(problemAsQuestion(p), r.answers[p.id])).length) / qs.length) : 0;
  }
  const items = def.kind === 'design' ? r.problemIds : r.promptIds;
  const n = rubricFor(def.kind).length;
  return items.length ? Math.round((100 * items.reduce((a, id) => a + (r.checked[id]?.length ?? 0) / n, 0)) / items.length) : 0;
}

export function InterviewLoop() {
  const session = useLoopSession((s) => s.session);
  const def = session ? loopByRole[session.role] : undefined;
  if (session && def && session.status === 'active') return <LoopRunner def={def} session={session} />;
  if (session && def && session.status === 'report') return <LoopReport def={def} session={session} />;
  return <LoopIntro />;
}

function LoopIntro() {
  const role = useProgress((s) => s.profile.role);
  const history = useProgress((s) => s.loops.history);
  const solvedMap = useProgress((s) => s.problems);
  const start = useLoopSession((s) => s.start);
  const [params] = useSearchParams();
  const wanted = params.get('role') ?? '';
  const [pick, setPick] = useState<string>(loopByRole[wanted] ? wanted : loopByRole[role] ? role : 'ml-engineer');
  const def = loopByRole[pick];

  const begin = () => {
    const seen = new Set(Object.entries(solvedMap).filter(([, r]) => r.status === 'solved').map(([id]) => id));
    const seed = `${pick}:${Date.now()}`;
    const rounds = def.rounds.map((r, i) => {
      const key = `${seed}:${i}`;
      switch (r.kind) {
        case 'coding': {
          let ids = drawSlots(r.slots, problems, seen, key);
          if (!ids.length && r.fallback) ids = drawSlots(r.fallback, problems, seen, key);
          return { problemIds: ids, promptIds: [] };
        }
        case 'quiz':
          return { problemIds: drawFresh(gradableIn(r.topics, problems), r.count, seen, key).map((p) => p.id), promptIds: [] };
        case 'design':
          return { problemIds: drawFresh(openIn(r.topics, problems), 1, seen, key).map((p) => p.id), promptIds: [] };
        case 'behavioural':
          return { problemIds: [], promptIds: drawFresh(r.prompts === 'research' ? RESEARCH_PROMPTS : BEHAVIOURAL_PROMPTS, r.count, new Set(), key).map((p) => p.id) };
        case 'talk':
          return { problemIds: [], promptIds: drawFresh(TALK_PROMPTS, 1, new Set(), key).map((p) => p.id) };
      }
    });
    start(pick, rounds, def.rounds[0].minutes);
    playSound('click');
  };

  return (
    <div className="mx-auto max-w-5xl">
      <Link to="/interview" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Interview prep
      </Link>
      <PageHeader
        eyebrow="Interview conditions"
        title="Interview Loop"
        subtitle="A full onsite in one sitting: four timed rounds back to back for the role you choose, then a report. Coding and knowledge rounds are marked for you; design, talk and behavioural rounds you grade against a rubric after seeing a model answer."
        icon={<Mic className="h-7 w-7" />}
      />
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {LOOPS.map((l) => (
          <button key={l.role} type="button" onClick={() => setPick(l.role)} aria-pressed={pick === l.role} className={cn('rounded-2xl border px-4 py-3 text-left transition-colors', pick === l.role ? 'border-brand bg-brand/10' : 'border-line bg-surface hover:border-line-strong')}>
            <div className="font-display font-bold text-ink">{l.title}</div>
            <div className="text-xs text-muted">{l.rounds.reduce((a, r) => a + r.minutes, 0)} minutes</div>
          </button>
        ))}
      </div>
      <Card className="mt-5 p-5 sm:p-6">
        <div className="font-display text-xl font-bold text-ink">{def.title} loop</div>
        <p className="mt-1 text-sm text-muted">{def.blurb}</p>
        <ol className="mt-4 grid gap-2 sm:grid-cols-2">
          {def.rounds.map((r, i) => {
            const Cmp = KIND_ICON[r.kind];
            return (
              <li key={i} className="flex items-center gap-3 rounded-xl border border-line px-3 py-2.5">
                <span className="grid h-9 w-9 shrink-0 place-items-center rounded-xl bg-brand-gradient text-white">
                  <Cmp className="h-4.5 w-4.5" />
                </span>
                <span className="min-w-0 flex-1">
                  <span className="block font-semibold text-ink">
                    {i + 1}. {r.title}
                  </span>
                  <span className="block text-xs text-muted">{r.minutes} minutes</span>
                </span>
              </li>
            );
          })}
        </ol>
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <span className="text-xs text-faint">Find a quiet hour. Leaving the page keeps your place, but the clock keeps running, as it would in a real loop.</span>
          <Button variant="primary" size="lg" onClick={begin}>
            Start the loop <ArrowRight className="h-5 w-5" />
          </Button>
        </div>
      </Card>
      {history.length > 0 && (
        <Card className="mt-6 p-5">
          <SectionTitle>Your loops</SectionTitle>
          <div className="divide-y divide-line">
            {[...history]
              .reverse()
              .slice(0, 8)
              .map((h) => (
                <div key={h.at} className="flex items-center gap-3 py-2 text-sm">
                  <span className="font-semibold text-ink">{loopByRole[h.role]?.title ?? h.role}</span>
                  <Badge tone={loopSignal(h.score).tone}>{h.score}%</Badge>
                  <span className="truncate text-muted">{h.rounds.map((r) => `${r.title} ${r.score}%`).join(' · ')}</span>
                  <span className="ml-auto shrink-0 text-xs text-faint">{new Date(h.at).toLocaleDateString()}</span>
                </div>
              ))}
          </div>
        </Card>
      )}
    </div>
  );
}

function LoopRunner({ def, session }: { def: LoopDef; session: LoopSession }) {
  const i = session.current;
  const round = def.rounds[i];
  const state = session.rounds[i];
  const store = useLoopSession();
  const now = useNow();
  const left = (state.deadline ?? now) - now;
  const advancing = useRef(false);
  useEffect(() => {
    advancing.current = false;
  }, [i]);

  const next = useCallback(() => {
    if (advancing.current) return;
    advancing.current = true;
    const latest = useLoopSession.getState().session?.rounds[i] ?? state;
    const score = scoreRound(round, latest);
    store.advance(score, def.rounds[i + 1]?.minutes ?? null);
    playSound('complete');
  }, [def.rounds, i, round, state, store]);

  // Time's up: auto-marked rounds end; self-graded rounds move on to grading.
  useEffect(() => {
    if (state.phase !== 'work' || left > 0) return;
    if (round.kind === 'coding') next();
    else store.patchRound(i, { phase: 'grade' });
  }, [left, state.phase, round.kind, next, store, i]);

  return (
    <div className="mx-auto max-w-5xl">
      <div className="sticky top-0 z-10 -mx-4 mb-5 flex flex-wrap items-center gap-3 border-b border-line bg-bg/85 px-4 py-3 backdrop-blur sm:mx-0 sm:rounded-2xl sm:border sm:px-5">
        <div className="min-w-0">
          <div className="text-xs font-bold tracking-wide text-faint uppercase">
            {def.title} loop · round {i + 1} of {def.rounds.length}
          </div>
          <div className="truncate font-display font-bold text-ink">{round.title}</div>
        </div>
        <div className="ml-auto">{state.phase === 'work' ? <ClockPill left={left} /> : <Badge tone="brand">Grading: no clock</Badge>}</div>
      </div>
      <ProgressBar value={i / def.rounds.length} className="mb-5" />
      {round.kind === 'coding' && <CodingRoundView index={i} state={state} onFinish={next} />}
      {round.kind === 'quiz' && <QuizRoundView index={i} state={state} onNext={next} />}
      {(round.kind === 'design' || round.kind === 'behavioural' || round.kind === 'talk') && <WrittenRoundView index={i} kind={round.kind} state={state} onNext={next} />}
    </div>
  );
}

function CodingRoundView({ index, state, onFinish }: { index: number; state: LoopRoundState; onFinish: () => void }) {
  const store = useLoopSession();
  const [tab, setTab] = useState(0);
  const list = state.problemIds.map((id) => problemById[id]).filter(Boolean);
  const p = list[Math.min(tab, list.length - 1)];
  if (!p?.exercise)
    return (
      <Card className="p-6">
        <p className="text-muted">No coding problem is available for this round.</p>
        <Button className="mt-4" variant="primary" onClick={onFinish}>
          Skip to the next round <ArrowRight className="h-4 w-4" />
        </Button>
      </Card>
    );
  return (
    <div>
      {list.length > 1 && (
        <div className="mb-3 flex gap-2">
          {list.map((x, k) => (
            <Button key={x.id} size="sm" variant={k === tab ? 'primary' : 'secondary'} onClick={() => setTab(k)}>
              {state.passed[x.id] && <CircleCheck className="h-4 w-4" />} Problem {k + 1}
            </Button>
          ))}
        </div>
      )}
      <ExamCodeTask
        key={p.id}
        exercise={p.exercise}
        prompt={p.prompt}
        draft={state.drafts[p.id]}
        passed={Boolean(state.passed[p.id])}
        onDraft={(code) => store.setDraft(index, p.id, code)}
        onResult={(ok) => store.setPassed(index, p.id, ok)}
        label="Coding"
        banner={p.assisted ? <div className="-mt-2 mb-4"><AssistedBanner /></div> : undefined}
        note="Talk through your approach as you go. Run the hidden tests as often as you like."
        passText="All hidden tests pass."
      />
      <div className="mt-4 flex justify-end">
        <Button variant="primary" onClick={onFinish}>
          <Flag className="h-4 w-4" /> Finish this round
        </Button>
      </div>
    </div>
  );
}

function QuizRoundView({ index, state, onNext }: { index: number; state: LoopRoundState; onNext: () => void }) {
  const store = useLoopSession();
  const qs = useMemo(() => state.problemIds.map((id) => problemById[id]).filter(Boolean).map(problemAsQuestion), [state.problemIds]);
  const review = state.phase !== 'work';
  const right = qs.filter((q) => isAnswerCorrect(q, state.answers[q.id])).length;
  return (
    <div className="space-y-4">
      {review && (
        <Card className="flex flex-wrap items-center gap-4 p-5">
          <div className="font-display text-2xl font-bold text-ink">
            {right}/{qs.length} correct
          </div>
          <span className="text-sm text-muted">Read the explanations below for the ones you missed.</span>
          <Button className="ml-auto" variant="primary" onClick={onNext}>
            Next round <ArrowRight className="h-4 w-4" />
          </Button>
        </Card>
      )}
      {qs.map((q, k) => (
        <Card key={q.id} className="p-5">
          <Badge tone="brand" className="mb-2">
            Question {k + 1}
          </Badge>
          <ExamQuestionView q={q} answer={state.answers[q.id]} onChange={(a) => store.setAnswer(index, q.id, a)} review={review} />
        </Card>
      ))}
      {!review && (
        <div className="flex justify-end">
          <Button variant="primary" onClick={() => store.patchRound(index, { phase: 'grade' })}>
            <Flag className="h-4 w-4" /> Submit answers
          </Button>
        </div>
      )}
    </div>
  );
}

function RubricChecklist({ items, checked, onToggle }: { items: string[]; checked: number[]; onToggle: (k: number) => void }) {
  return (
    <div className="grid gap-1.5">
      {items.map((text, k) => {
        const on = checked.includes(k);
        return (
          <button key={k} type="button" onClick={() => onToggle(k)} aria-pressed={on} className={cn('flex items-start gap-2.5 rounded-xl border px-3 py-2 text-left text-sm transition-colors', on ? 'border-emerald-400/50 bg-emerald-500/[0.07] text-ink' : 'border-line text-ink-soft hover:border-line-strong')}>
            {on ? <SquareCheckBig className="mt-0.5 h-4 w-4 shrink-0 text-good" /> : <Square className="mt-0.5 h-4 w-4 shrink-0 text-faint" />}
            {text}
          </button>
        );
      })}
    </div>
  );
}

function WrittenRoundView({ index, kind, state, onNext }: { index: number; kind: 'design' | 'behavioural' | 'talk'; state: LoopRoundState; onNext: () => void }) {
  const store = useLoopSession();
  const grading = state.phase !== 'work';
  const rubric = rubricFor(kind);
  const items: Array<{ id: string; title: string; prompt: string; model?: string }> =
    kind === 'design'
      ? state.problemIds
          .map((id) => problemById[id])
          .filter(Boolean)
          .map((p) => ({ id: p.id, title: p.title, prompt: p.prompt, model: p.solution }))
      : state.promptIds.map((id) => ({ id, title: kind === 'talk' ? 'Your talk' : 'Question', prompt: PROMPTS[id]?.text ?? id }));
  const placeholder =
    kind === 'design'
      ? 'Sketch your design: requirements and constraints, the metric, data and labels, a baseline then a better model, serving, evaluation and launch, monitoring.'
      : kind === 'talk'
        ? 'Outline the talk: problem, key idea, method, evidence, limitations, takeaway. Then give it out loud, timed.'
        : 'Bullet points are fine: situation, what you did, the result, what you learned. Then say it out loud in about two minutes.';
  return (
    <div className="space-y-4">
      {items.length === 0 && <Card className="p-5 text-muted">Nothing to show for this round.</Card>}
      {items.map((it) => (
        <Card key={it.id} className="p-5 sm:p-6">
          <div className="text-xs font-bold tracking-wide text-faint uppercase">{it.title}</div>
          <div className="mt-1 text-ink">
            <Markdown small>{it.prompt}</Markdown>
          </div>
          <textarea
            value={state.drafts[it.id] ?? ''}
            onChange={(e) => store.setDraft(index, it.id, e.target.value)}
            readOnly={grading}
            placeholder={placeholder}
            aria-label="Your answer"
            className="mt-3 min-h-40 w-full resize-y rounded-xl border border-line bg-surface-2 px-3.5 py-3 text-[0.95rem] text-ink outline-none placeholder:text-faint focus:border-brand"
          />
          {grading && (
            <div className="mt-4 space-y-3">
              {it.model && (
                <div className="rounded-xl border border-line bg-surface-2/60 px-4 py-3">
                  <div className="mb-1 text-xs font-bold tracking-wide text-faint uppercase">A strong answer covers</div>
                  <Markdown small>{it.model}</Markdown>
                </div>
              )}
              <div>
                <div className="mb-2 text-sm font-bold text-ink">Tick what your answer really did</div>
                <RubricChecklist items={rubric} checked={state.checked[it.id] ?? []} onToggle={(k) => store.toggleCheck(index, it.id, k)} />
              </div>
            </div>
          )}
        </Card>
      ))}
      <div className="flex justify-end">
        {grading ? (
          <Button variant="primary" onClick={onNext}>
            Save my grade and continue <ArrowRight className="h-4 w-4" />
          </Button>
        ) : (
          <Button variant="primary" onClick={() => store.patchRound(index, { phase: 'grade' })}>
            <Flag className="h-4 w-4" /> I’m done: show the rubric
          </Button>
        )}
      </div>
    </div>
  );
}

function LoopReport({ def, session }: { def: LoopDef; session: LoopSession }) {
  const recordLoop = useProgress((s) => s.recordLoop);
  const store = useLoopSession();
  const scores = session.rounds.map((r) => r.score ?? 0);
  const total = loopScore(scores);
  const signal = loopSignal(total);

  useEffect(() => {
    if (session.recorded) return;
    store.markRecorded();
    recordLoop({ role: def.role, score: total, rounds: def.rounds.map((r, i) => ({ kind: r.kind, title: r.title, score: scores[i] })) });
    if (total >= 80) celebrate('big');
  }, [session.recorded, store, recordLoop, def, total, scores]);

  return (
    <div className="mx-auto max-w-4xl">
      <Card className="mb-6 flex flex-wrap items-center gap-5 p-6">
        <Mascot size={88} mood={total >= 80 ? 'cheer' : total >= 60 ? 'happy' : 'think'} />
        <div className="min-w-0 flex-1">
          <div className="text-xs font-bold tracking-wide text-faint uppercase">{def.title} loop report</div>
          <div className="font-display text-3xl font-bold text-ink">{total}%</div>
          <Badge tone={signal.tone}>{signal.label}</Badge>
          <p className="mt-2 text-sm text-muted">{signal.blurb}</p>
        </div>
      </Card>
      <Card className="p-5 sm:p-6">
        <SectionTitle>Round by round</SectionTitle>
        <div className="space-y-4">
          {def.rounds.map((r, i) => {
            const Cmp = KIND_ICON[r.kind];
            const study = def.study[r.kind] ? lessonById[def.study[r.kind]!] : undefined;
            return (
              <div key={i}>
                <div className="mb-1 flex items-center gap-2 text-sm">
                  <Cmp className="h-4 w-4 text-brand-ink" />
                  <span className="font-semibold text-ink">{r.title}</span>
                  <span className="ml-auto font-bold text-ink tabular">{scores[i]}%</span>
                </div>
                <ProgressBar value={scores[i] / 100} />
                {scores[i] < 60 && study && (
                  <Link to={`/lesson/${study.id}`} className="mt-1 inline-flex items-center gap-1 text-xs font-semibold text-brand-ink hover:underline">
                    <BookOpen className="h-3 w-3" /> Brush up: {study.title}
                  </Link>
                )}
              </div>
            );
          })}
        </div>
      </Card>
      <div className="mt-6 flex flex-wrap items-start gap-3">
        <Mascot size={56} mood="think" />
        <SpeechBubble>This is practice, not a prediction: real loops vary by company and interviewer. What it measures is whether you can do each kind of round, under time, today.</SpeechBubble>
      </div>
      <div className="mt-6 flex flex-wrap gap-2">
        <Button variant="primary" onClick={store.clear}>
          <RotateCcw className="h-4 w-4" /> Another loop
        </Button>
        <Link to="/interview" onClick={store.clear}>
          <Button variant="secondary">
            Interview prep <ArrowRight className="h-4 w-4" />
          </Button>
        </Link>
      </div>
    </div>
  );
}
