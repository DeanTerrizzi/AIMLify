import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, ArrowRight, CircleCheck, CircleX, Code2, Flag, Play, RotateCcw, Timer } from 'lucide-react';
import { CodeEditor } from '@/components/CodeEditor';
import { ClockPill, ExamCodeTask, useNow } from '@/components/ExamParts';
import { Markdown } from '@/components/Markdown';
import { Mascot, SpeechBubble } from '@/components/Mascot';
import { Badge, Button, Card, DIFFICULTY, Modal, PageHeader, SectionTitle } from '@/components/ui';
import { problemById, problems } from '@/content';
import { formatClock } from '@/lib/format';
import { celebrate, playSound } from '@/lib/fx';
import { drawSlots, roundFormatById, ROUND_FORMATS, slotPool } from '@/lib/rounds';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';
import { useRoundSession, type RoundSession } from '@/store/roundSession';
import { AssistedBanner } from './ProblemPage';

export function CodingRound() {
  const session = useRoundSession((s) => s.session);
  if (session?.status === 'active') return <RoundRunner session={session} />;
  if (session?.status === 'review') return <RoundReview session={session} />;
  return <RoundIntro />;
}

function RoundIntro() {
  const rounds = useProgress((s) => s.rounds);
  const start = useRoundSession((s) => s.start);
  const begin = (formatId: string) => {
    const f = roundFormatById[formatId];
    const ids = drawSlots(f.slots, problems, new Set(rounds.seen), `${formatId}:${Date.now()}`);
    if (!ids.length) return;
    start(formatId, ids, f.minutes);
    playSound('click');
  };
  return (
    <div className="mx-auto max-w-5xl">
      <Link to="/interview" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Interview prep
      </Link>
      <PageHeader
        eyebrow="Interview conditions"
        title="Coding Round"
        subtitle="A coding judge with a clock. Like a real round: no hints and no solutions until time is up, but run the hidden tests as often as you like. Each new round draws problems you haven't seen first."
        icon={<Timer className="h-7 w-7" />}
      />
      <div className="grid gap-5 md:grid-cols-2">
        {ROUND_FORMATS.map((f) => {
          const pools = f.slots.map((s) => slotPool(s, problems).length);
          const ready = pools.every((n) => n > 0);
          return (
            <Card key={f.id} className="flex flex-col p-5">
              <div className="flex items-center gap-2">
                <div className="font-display text-xl font-bold text-ink">{f.title}</div>
                <Badge>
                  {f.slots.length} problem{f.slots.length === 1 ? '' : 's'} · {f.minutes} min
                </Badge>
              </div>
              <p className="mt-1 flex-1 text-sm text-muted">{f.blurb}</p>
              <div className="mt-4 flex items-center justify-between gap-3">
                <span className="text-xs text-faint">{new Set(f.slots.flatMap((s) => slotPool(s, problems).map((p) => p.id))).size} problems in the bank</span>
                <Button variant="primary" onClick={() => begin(f.id)} disabled={!ready}>
                  <Play className="h-4 w-4" /> Start round
                </Button>
              </div>
            </Card>
          );
        })}
      </div>
      {rounds.history.length > 0 && (
        <Card className="mt-8 p-5">
          <SectionTitle>Recent rounds</SectionTitle>
          <div className="divide-y divide-line">
            {[...rounds.history]
              .reverse()
              .slice(0, 8)
              .map((r) => (
                <div key={r.at} className="flex items-center gap-3 py-2 text-sm">
                  {r.solved === r.total ? <CircleCheck className="h-4 w-4 text-good" /> : <CircleX className="h-4 w-4 text-faint" />}
                  <span className="font-semibold text-ink">{roundFormatById[r.format]?.title ?? r.format}</span>
                  <span className="text-muted">
                    {r.solved}/{r.total} solved in {formatClock(r.seconds * 1000)}
                  </span>
                  <span className="ml-auto text-xs text-faint">{new Date(r.at).toLocaleDateString()}</span>
                </div>
              ))}
          </div>
        </Card>
      )}
      <div className="mt-8 flex items-start gap-3">
        <Mascot size={64} mood="think" />
        <SpeechBubble>Talk through your plan before you type, write the simplest correct version first, then test the edge cases: empty input, one element, duplicates, huge values.</SpeechBubble>
      </div>
    </div>
  );
}

function RoundRunner({ session }: { session: RoundSession }) {
  const store = useRoundSession();
  const recordRound = useProgress((s) => s.recordRound);
  const attemptProblem = useProgress((s) => s.attemptProblem);
  const format = roundFormatById[session.format];
  const list = useMemo(() => session.problemIds.map((id) => problemById[id]).filter(Boolean), [session.problemIds]);
  const now = useNow();
  const left = session.deadline - now;
  const [confirm, setConfirm] = useState(false);
  const done = useRef(false);
  const index = Math.min(session.current, list.length - 1);
  const p = list[index];
  const solved = list.filter((x) => session.passedAfter[x.id] !== undefined).length;

  const finish = useCallback(() => {
    if (done.current) return;
    done.current = true;
    const latest = useRoundSession.getState().session ?? session;
    const seconds = Math.round((Math.min(Date.now(), latest.deadline) - latest.startedAt) / 1000);
    const solvedIds = latest.problemIds.filter((id) => latest.passedAfter[id] !== undefined);
    recordRound({ format: latest.format, solved: solvedIds.length, total: latest.problemIds.length, seconds }, latest.problemIds);
    for (const id of solvedIds) attemptProblem(id, true);
    store.finish();
    if (solvedIds.length === latest.problemIds.length) celebrate('big');
    else playSound('complete');
  }, [attemptProblem, recordRound, session, store]);

  useEffect(() => {
    if (left <= 0) finish();
  }, [left, finish]);

  if (!p) return null;
  return (
    <div className="mx-auto max-w-5xl">
      <div className="sticky top-0 z-10 -mx-4 mb-5 flex flex-wrap items-center gap-3 border-b border-line bg-bg/85 px-4 py-3 backdrop-blur sm:mx-0 sm:rounded-2xl sm:border sm:px-5">
        <div className="min-w-0">
          <div className="text-xs font-bold tracking-wide text-faint uppercase">Coding round</div>
          <div className="truncate font-display font-bold text-ink">{format?.title ?? 'Round'}</div>
        </div>
        <div className="ml-auto">
          <ClockPill left={left} />
        </div>
        <Button variant="primary" onClick={() => (solved < list.length ? setConfirm(true) : finish())}>
          <Flag className="h-4 w-4" /> Finish
        </Button>
      </div>
      <div className="mb-4 flex flex-wrap gap-2">
        {list.map((x, i) => (
          <button key={x.id} type="button" onClick={() => store.go(i)} className={cn('inline-flex items-center gap-2 rounded-xl border px-3 py-2 text-sm font-semibold transition-colors', i === index ? 'border-brand bg-brand/10 text-ink' : 'border-line text-muted hover:text-ink')}>
            {session.passedAfter[x.id] !== undefined ? <CircleCheck className="h-4 w-4 text-good" /> : <Code2 className="h-4 w-4" />} Problem {i + 1}
          </button>
        ))}
      </div>
      <ExamCodeTask
        key={p.id}
        exercise={p.exercise!}
        prompt={p.prompt}
        draft={session.drafts[p.id]}
        passed={session.passedAfter[p.id] !== undefined}
        onDraft={(code) => store.setDraft(p.id, code)}
        onResult={(ok) => store.recordRun(p.id, ok)}
        label={`Problem ${index + 1} of ${list.length} · ${DIFFICULTY[p.difficulty - 1].label}`}
        banner={p.assisted ? <div className="-mt-2 mb-4"><AssistedBanner /></div> : undefined}
        note="No hints until time is up. Run the hidden tests as often as you like."
        passText="All hidden tests pass. Solved!"
      />
      <Modal open={confirm} onClose={() => setConfirm(false)} labelledBy="finish-title">
        <h2 id="finish-title" className="font-display text-xl font-bold text-ink">
          Finish with {list.length - solved} unsolved?
        </h2>
        <p className="mt-2 text-sm text-muted">You have {formatClock(left)} left. In a real round, a clear explanation of a partial solution still earns credit: say what you would do next.</p>
        <div className="mt-5 flex justify-end gap-2">
          <Button variant="ghost" onClick={() => setConfirm(false)}>
            Keep going
          </Button>
          <Button
            variant="primary"
            onClick={() => {
              setConfirm(false);
              finish();
            }}
          >
            <Flag className="h-4 w-4" /> Finish now
          </Button>
        </div>
      </Modal>
    </div>
  );
}

function RoundReview({ session }: { session: RoundSession }) {
  const clear = useRoundSession((s) => s.clear);
  const list = session.problemIds.map((id) => problemById[id]).filter(Boolean);
  const solved = list.filter((p) => session.passedAfter[p.id] !== undefined).length;
  const used = (session.finishedAt ?? session.deadline) - session.startedAt;
  return (
    <div className="mx-auto max-w-5xl">
      <Card className="mb-6 flex flex-wrap items-center gap-5 p-6">
        <Mascot size={88} mood={solved === list.length ? 'cheer' : 'think'} />
        <div className="min-w-0 flex-1">
          <div className="text-xs font-bold tracking-wide text-faint uppercase">{roundFormatById[session.format]?.title ?? 'Coding'} round</div>
          <div className="font-display text-3xl font-bold text-ink">
            {solved}/{list.length} solved
          </div>
          <div className="text-muted">in {formatClock(Math.min(used, session.deadline - session.startedAt))}. Below: each problem's worked solution and a reference implementation to compare with yours.</div>
        </div>
        <div className="flex flex-wrap gap-2">
          <Button variant="primary" onClick={clear}>
            <RotateCcw className="h-4 w-4" /> Another round
          </Button>
          <Link to="/interview" onClick={clear}>
            <Button variant="secondary">
              Interview prep <ArrowRight className="h-4 w-4" />
            </Button>
          </Link>
        </div>
      </Card>
      <div className="space-y-6">
        {list.map((p, i) => {
          const after = session.passedAfter[p.id];
          return (
            <Card key={p.id} className="p-5 sm:p-6">
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <Badge tone={after !== undefined ? 'good' : 'bad'}>
                  {after !== undefined ? <CircleCheck className="h-3.5 w-3.5" /> : <CircleX className="h-3.5 w-3.5" />} Problem {i + 1}: {after !== undefined ? `solved at ${formatClock(after)}` : 'not solved'}
                </Badge>
                <span className="text-xs text-faint">
                  {session.runs[p.id] ?? 0} test run{(session.runs[p.id] ?? 0) === 1 ? '' : 's'}
                </span>
                <Link to={`/practice/${p.id}`} className="ml-auto text-sm font-semibold text-brand-ink hover:underline">
                  Open in practice
                </Link>
              </div>
              <div className="font-display text-xl font-bold text-ink">{p.title}</div>
              <div className="mt-3 rounded-xl border border-line bg-surface-2/60 px-4 py-3">
                <div className="mb-1 text-xs font-bold tracking-wide text-faint uppercase">Worked solution</div>
                <Markdown small>{p.solution}</Markdown>
              </div>
              <div className="mt-4 grid gap-4 lg:grid-cols-2">
                <div>
                  <div className="mb-1 text-xs font-bold tracking-wide text-faint uppercase">Your code</div>
                  <CodeEditor value={session.drafts[p.id] ?? p.exercise?.starter ?? ''} readOnly minHeight="80px" />
                </div>
                {p.exercise?.solution && (
                  <div>
                    <div className="mb-1 text-xs font-bold tracking-wide text-faint uppercase">Reference</div>
                    <CodeEditor value={p.exercise.solution} readOnly minHeight="80px" />
                  </div>
                )}
              </div>
            </Card>
          );
        })}
      </div>
    </div>
  );
}
