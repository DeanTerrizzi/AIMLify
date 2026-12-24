import { useCallback, useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, Boxes, CircleCheck, CircleX, CornerDownLeft, Play, RotateCcw, SkipForward, Timer } from 'lucide-react';
import { Mascot } from '@/components/Mascot';
import { Badge, Button, Card, PageHeader, ProgressBar, Stat } from '@/components/ui';
import { parseShape, sameShape, shapeQuestion, showShape, type ShapeQuestion } from '@/lib/drills';
import { duration } from '@/lib/format';
import { celebrate, playSound } from '@/lib/fx';
import { useInterval } from '@/lib/hooks';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

const SPRINT_SECONDS = 180;

interface Result {
  q: ShapeQuestion;
  given: number[] | null;
  ok: boolean;
}

export function ShapeSprint() {
  const record = useProgress((s) => s.recordShapes);
  const best = useProgress((s) => s.drills.shapes.best);
  const [phase, setPhase] = useState<'ready' | 'play' | 'done'>('ready');
  const [rng, setRng] = useState(() => new Random());
  const [q, setQ] = useState<ShapeQuestion | null>(null);
  const [input, setInput] = useState('');
  const [results, setResults] = useState<Result[]>([]);
  const [left, setLeft] = useState(SPRINT_SECONDS);
  const [invalid, setInvalid] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const last = results[results.length - 1];

  useEffect(() => {
    if (phase === 'play') inputRef.current?.focus();
  }, [phase, q]);

  const start = () => {
    const r = new Random();
    setRng(r);
    setResults([]);
    setLeft(SPRINT_SECONDS);
    setQ(shapeQuestion(r));
    setInput('');
    setPhase('play');
  };

  const finish = useCallback(
    (res: Result[]) => {
      setPhase('done');
      const correct = res.filter((r) => r.ok).length;
      record(correct);
      playSound('complete');
      if (correct > best && correct > 0) celebrate('big');
    },
    [record, best],
  );

  useInterval(
    () => {
      setLeft((l) => Math.max(0, l - 1));
    },
    phase === 'play' ? 1000 : null,
  );

  useEffect(() => {
    if (phase === 'play' && left === 0) finish(results);
  }, [left, phase, finish, results]);

  const answer = (skip: boolean) => {
    if (phase !== 'play' || !q) return;
    const given = skip ? null : parseShape(input);
    if (!skip && given === null) {
      setInvalid(true);
      return;
    }
    setInvalid(false);
    const ok = given !== null && sameShape(given, q.answer);
    playSound(ok ? 'tick' : skip ? 'click' : 'wrong');
    setResults((rs) => [...rs, { q, given, ok }]);
    setQ(shapeQuestion(rng));
    setInput('');
  };

  /** The buttons beside the answer box must not take focus from it: that would close a phone's keyboard. */
  const keepFocus = (e: { preventDefault: () => void }) => e.preventDefault();
  const press = (skip: boolean) => {
    answer(skip);
    inputRef.current?.focus();
  };

  const correct = results.filter((r) => r.ok).length;
  const attempted = results.filter((r) => r.given !== null).length;

  return (
    <div className="mx-auto max-w-4xl">
      <Link to="/interview" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Interview prep
      </Link>
      <PageHeader
        title="Tensor Shape Sprint"
        subtitle="What shape comes out? Linear layers, broadcasting, attention heads, convolutions, reductions. Shape bugs are the most common bug in ML code, and ML coding interviews expect you to track shapes in your head."
        icon={<Boxes className="h-7 w-7" />}
      />

      {phase === 'ready' && (
        <Card className="flex flex-wrap items-center gap-5 p-5 sm:gap-8 sm:p-8">
          <Mascot size={130} mood="happy" />
          <div className="min-w-0 flex-1 space-y-3 text-ink-soft">
            <p>Each question is a few lines of PyTorch. Type the shape of the last result, like <span className="font-mono">32, 10</span> or <span className="font-mono">(8, 12, 64, 64)</span>. For a scalar, type <span className="font-mono">()</span>.</p>
            <p className="text-sm text-muted">Tip: work right to left. Broadcasting aligns trailing dimensions; matmul eats the shared inner one.</p>
            <Badge tone="brand">Best: {best} correct</Badge>
            <div>
              <Button variant="primary" size="lg" onClick={start}>
                <Play className="h-5 w-5" /> Start sprint
              </Button>
            </div>
          </div>
        </Card>
      )}

      {phase === 'play' && q && (
        <Card className="p-6 sm:p-8">
          <div className="mb-5 flex items-center gap-4">
            <Badge tone={left <= 20 ? 'bad' : 'brand'}>
              <Timer className="h-3.5 w-3.5" /> {duration(left)}
            </Badge>
            <ProgressBar value={left / SPRINT_SECONDS} className="flex-1" />
            <span className="text-sm font-semibold text-muted tabular">✅ {correct}</span>
          </div>
          <pre className="overflow-x-auto rounded-2xl border border-line bg-[var(--am-code-bg)] px-5 py-5 font-mono text-[15px] leading-relaxed text-ink">
            {q.code.map((line, i) => (
              <div key={i}>{line}</div>
            ))}
            <div className="mt-2 text-faint"># shape of the last result?</div>
          </pre>
          <div className="mt-6 flex flex-wrap items-center gap-2 sm:flex-nowrap sm:gap-3">
            <input
              ref={inputRef}
              value={input}
              onChange={(e) => {
                setInput(e.target.value);
                setInvalid(false);
              }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') answer(false);
                if (e.key === 'Escape') answer(true);
              }}
              autoCapitalize="off"
              autoCorrect="off"
              autoComplete="off"
              spellCheck={false}
              enterKeyHint="done"
              aria-label="The shape of the last result"
              placeholder="e.g. 32, 10"
              className={cn('tabular min-w-0 basis-full rounded-2xl border bg-surface px-3 py-4 text-center font-mono text-2xl text-ink outline-none focus:border-brand sm:flex-1 sm:basis-auto sm:px-5', invalid ? 'border-rose-400' : 'border-line')}
            />
            <Button variant="primary" size="lg" className="flex-1 px-4! sm:flex-none" onMouseDown={keepFocus} onClick={() => press(false)} title="Submit (Enter)">
              <CornerDownLeft className="h-5 w-5" /> <span className="sm:sr-only">Submit</span>
            </Button>
            <Button variant="ghost" size="lg" className="px-4! sm:px-6!" onMouseDown={keepFocus} onClick={() => press(true)} title="Skip (Esc)">
              <SkipForward className="h-5 w-5" /> Skip
            </Button>
          </div>
          {invalid && <p className="mt-2 text-sm text-bad-ink">Type the dimensions as numbers separated by commas, or () for a scalar.</p>}
          {last && (
            <div className={cn('animate-rise mt-4 flex items-start gap-2 text-sm', last.ok ? 'text-good-ink' : 'text-muted')}>
              {last.ok ? <CircleCheck className="mt-0.5 h-4 w-4 shrink-0" /> : <CircleX className="mt-0.5 h-4 w-4 shrink-0 text-bad" />}
              <span>
                Previous: <b className="font-mono">{showShape(last.q.answer)}</b>. {last.q.explanation}
              </span>
            </div>
          )}
          <div className="mt-6 text-center">
            <Button variant="ghost" size="sm" onClick={() => finish(results)}>
              End sprint
            </Button>
          </div>
        </Card>
      )}

      {phase === 'done' && (
        <div className="space-y-5">
          <Card className="flex flex-wrap items-center gap-6 p-8">
            <Mascot size={110} mood={correct >= best && correct > 0 ? 'cheer' : 'happy'} />
            <div className="min-w-0 flex-1">
              <div className="text-sm text-muted">Correct shapes</div>
              <div className="font-display text-5xl font-bold text-gradient">{correct}</div>
              <div className="text-muted">{correct >= best && correct > 0 ? 'New personal best! 🎉' : `Personal best: ${best}`}</div>
            </div>
            <Button variant="primary" size="lg" onClick={start}>
              <RotateCcw className="h-5 w-5" /> Go again
            </Button>
          </Card>
          <div className="grid grid-cols-3 gap-3">
            <Stat label="Attempted" value={attempted} />
            <Stat label="Accuracy" value={`${attempted ? Math.round((correct / attempted) * 100) : 0}%`} />
            <Stat label="Skipped" value={results.length - attempted} />
          </div>
          {results.some((r) => !r.ok) && (
            <Card className="p-6">
              <div className="mb-3 font-display text-lg font-bold text-ink">The shapes you missed</div>
              <div className="space-y-3 text-sm">
                {results
                  .filter((r) => !r.ok)
                  .slice(0, 10)
                  .map((r, i) => (
                    <div key={i} className="rounded-xl border border-line px-3 py-2">
                      <pre className="overflow-x-auto font-mono text-xs text-ink-soft">{r.q.code.join('\n')}</pre>
                      <div className="mt-1 text-muted">
                        {r.given ? (
                          <>
                            You: <span className="font-mono">{showShape(r.given)}</span> ·{' '}
                          </>
                        ) : null}
                        Answer: <b className="font-mono text-good-ink">{showShape(r.q.answer)}</b> — {r.q.explanation}
                      </div>
                    </div>
                  ))}
              </div>
            </Card>
          )}
        </div>
      )}
    </div>
  );
}
