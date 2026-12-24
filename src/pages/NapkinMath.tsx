import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, CornerDownLeft, NotebookPen, Play, RotateCcw, SkipForward, Timer } from 'lucide-react';
import { Mascot } from '@/components/Mascot';
import { Badge, Button, Card, PageHeader, ProgressBar, Segmented, Stat } from '@/components/ui';
import { napkinCorrect, napkinQuestion, NAPKIN_TOLERANCE, type NapkinQuestion } from '@/lib/drills';
import { tryEvaluate } from '@/lib/expr';
import { duration, niceNumber } from '@/lib/format';
import { playSound, celebrate } from '@/lib/fx';
import { useInterval } from '@/lib/hooks';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

type Mode = 'sprint' | 'blitz' | 'zen';
type Level = 'standard' | 'hard';

/** What a phone's number pad lacks but an estimate needs: the label and what it types. */
const EXTRA_KEYS = [
  { label: '×', types: '*', name: 'Times' },
  { label: '÷', types: '/', name: 'Divided by' },
  { label: '×10ⁿ', types: 'e', name: 'Times ten to the power' },
  { label: '^', types: '^', name: 'To the power' },
];

const MODES: Record<Mode, { label: string; seconds: number | null; count: number | null; desc: string }> = {
  sprint: { label: '20 in 10', seconds: 600, count: 20, desc: '20 estimates, 10 minutes. An answer counts if it lands within 25% of the reference.' },
  blitz: { label: '3-minute blitz', seconds: 180, count: null, desc: 'As many estimates as you can in three minutes.' },
  zen: { label: 'Zen practice', seconds: null, count: 10, desc: '10 estimates, no clock. Read every explanation.' },
};

interface Result {
  q: NapkinQuestion;
  given: number | null;
  correct: boolean;
  ms: number;
}

export function NapkinMath() {
  const record = useProgress((s) => s.recordNapkin);
  const best = useProgress((s) => s.napkin.best);
  const history = useProgress((s) => s.napkin.history);
  const [mode, setMode] = useState<Mode>('sprint');
  const [level, setLevel] = useState<Level>('standard');
  const [phase, setPhase] = useState<'ready' | 'play' | 'done'>('ready');
  const [seed, setSeed] = useState(1);
  const [qIndex, setQIndex] = useState(0);
  const [input, setInput] = useState('');
  const [results, setResults] = useState<Result[]>([]);
  const [elapsed, setElapsed] = useState(0);
  const [flash, setFlash] = useState<'right' | 'wrong' | null>(null);
  const startRef = useRef(0);
  const qStartRef = useRef(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const [touch] = useState(() => window.matchMedia?.('(pointer: coarse)').matches ?? false);
  const cfg = MODES[mode];

  const questions = useMemo(() => {
    const rng = new Random(seed);
    const out: NapkinQuestion[] = [];
    let last = '';
    while (out.length < 200) {
      const q = napkinQuestion(rng, level === 'hard');
      if (q.text === last) continue;
      last = q.text;
      out.push(q);
    }
    return out;
  }, [seed, level]);
  const q = questions[qIndex];

  const finish = useCallback(
    (res: Result[]) => {
      setPhase('done');
      const correct = res.filter((r) => r.correct).length;
      const wrong = res.filter((r) => r.given !== null && !r.correct).length;
      record({ mode, score: correct, correct, wrong });
      playSound('complete');
      if (correct >= (best[mode] ?? -Infinity) && correct > 0) celebrate('big');
    },
    [mode, record, best],
  );

  useInterval(
    () => {
      const e = (performance.now() - startRef.current) / 1000;
      setElapsed(e);
      if (cfg.seconds !== null && e >= cfg.seconds) finish(results);
    },
    phase === 'play' ? 200 : null,
  );

  useEffect(() => {
    if (phase === 'play') inputRef.current?.focus();
  }, [phase, qIndex]);

  const start = () => {
    setSeed(Math.floor(Math.random() * 1e9));
    setQIndex(0);
    setResults([]);
    setInput('');
    setElapsed(0);
    startRef.current = performance.now();
    qStartRef.current = performance.now();
    setPhase('play');
  };

  const answer = (skip = false) => {
    if (phase !== 'play' || !q) return;
    const given = skip ? null : tryEvaluate(input);
    if (!skip && given === null) return;
    const correct = given !== null && napkinCorrect(given, q.answer);
    const res = [...results, { q, given, correct, ms: performance.now() - qStartRef.current }];
    setResults(res);
    setInput('');
    qStartRef.current = performance.now();
    if (!skip) {
      setFlash(correct ? 'right' : 'wrong');
      playSound(correct ? 'tick' : 'wrong');
      setTimeout(() => setFlash(null), 250);
    }
    if (cfg.count !== null && res.length >= cfg.count) finish(res);
    else setQIndex((i) => i + 1);
  };

  /** The buttons beside the answer box must not take focus from it: that would close a phone's keyboard. */
  const keepFocus = (e: { preventDefault: () => void }) => e.preventDefault();
  const press = (skip: boolean) => {
    answer(skip);
    inputRef.current?.focus();
  };
  const type = (text: string) => {
    const box = inputRef.current;
    const at = box?.selectionStart ?? input.length;
    setInput(input.slice(0, at) + text + input.slice(box?.selectionEnd ?? at));
    // Put the cursor after what was typed, once the box shows it.
    requestAnimationFrame(() => {
      box?.focus();
      box?.setSelectionRange(at + text.length, at + text.length);
    });
  };

  const correct = results.filter((r) => r.correct).length;
  const wrong = results.filter((r) => r.given !== null && !r.correct).length;
  const skipped = results.filter((r) => r.given === null).length;
  const remaining = cfg.seconds !== null ? Math.max(0, cfg.seconds - elapsed) : null;
  const last = results[results.length - 1];

  const byKind = useMemo(() => {
    const m = new Map<string, { n: number; ok: number }>();
    for (const r of results) {
      const e = m.get(r.q.kind) ?? { n: 0, ok: 0 };
      e.n++;
      e.ok += r.correct ? 1 : 0;
      m.set(r.q.kind, e);
    }
    return [...m.entries()];
  }, [results]);

  return (
    <div className="mx-auto max-w-4xl">
      <Link to="/interview" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Interview prep
      </Link>
      <PageHeader
        title="Napkin Math Sprint"
        subtitle="Back-of-the-envelope estimates for memory, compute, speed, data and cost: the numbers ML system-design and infrastructure interviews expect you to work out on the spot."
        icon={<NotebookPen className="h-7 w-7" />}
      />

      {phase === 'ready' && (
        <Card className="p-5 sm:p-8">
          <div className="grid gap-6 md:grid-cols-[1fr_auto]">
            <div className="space-y-5">
              <div>
                <div className="mb-2 text-sm font-semibold text-ink-soft">Mode</div>
                <Segmented value={mode} onChange={setMode} options={(Object.keys(MODES) as Mode[]).map((m) => ({ value: m, label: MODES[m].label }))} />
                <p className="mt-2 text-sm text-muted">{cfg.desc}</p>
              </div>
              <div>
                <div className="mb-2 text-sm font-semibold text-ink-soft">Difficulty</div>
                <Segmented value={level} onChange={setLevel} options={[{ value: 'standard', label: 'Rules given' }, { value: 'hard', label: 'From memory' }]} />
                <p className="mt-2 text-sm text-muted">{level === 'standard' ? 'Questions remind you of the rule of thumb (like 6 × parameters × tokens).' : 'No reminders: you need the rules of thumb in your head.'}</p>
              </div>
              <div className="flex flex-wrap gap-2">
                {(Object.keys(MODES) as Mode[]).map((m) => (
                  <Badge key={m} tone="brand">
                    Best {MODES[m].label}: {best[m] ?? '—'}
                  </Badge>
                ))}
              </div>
              <Button variant="primary" size="lg" onClick={start}>
                <Play className="h-5 w-5" /> Start
              </Button>
            </div>
            <Mascot size={140} mood="happy" />
          </div>
          {history.length > 0 && (
            <div className="mt-8 border-t border-line pt-5">
              <div className="mb-2 text-sm font-semibold text-muted">Recent sessions</div>
              <div className="flex flex-wrap gap-2">
                {history
                  .slice(-10)
                  .reverse()
                  .map((h, i) => (
                    <Badge key={i}>
                      {MODES[h.mode as Mode]?.label ?? h.mode}: {h.score}
                    </Badge>
                  ))}
              </div>
            </div>
          )}
        </Card>
      )}

      {phase === 'play' && q && (
        <Card className="p-6 sm:p-8">
          <div className="mb-6 flex items-center gap-4">
            <Badge tone="brand">
              <Timer className="h-3.5 w-3.5" /> {remaining !== null ? duration(remaining) : duration(elapsed)}
            </Badge>
            <div className="flex-1">
              <ProgressBar value={cfg.count ? results.length / cfg.count : remaining !== null && cfg.seconds ? 1 - remaining / cfg.seconds : 0} />
            </div>
            <span className="text-sm font-semibold text-muted tabular">{cfg.count ? `${results.length + 1}/${cfg.count}` : `#${results.length + 1}`}</span>
          </div>
          <div className={cn('rounded-3xl border-2 px-5 py-8 transition-colors sm:px-8', flash === 'right' ? 'border-emerald-400 bg-emerald-500/10' : flash === 'wrong' ? 'border-rose-400 bg-rose-500/10' : 'border-line bg-surface-2/40')}>
            <div className="text-xs font-bold tracking-widest text-faint uppercase">{q.kind}</div>
            <div className="mt-2 font-display text-xl leading-snug font-semibold text-ink sm:text-2xl">{q.text}</div>
          </div>
          {/* An iPhone's number pad has no Enter key, so the answer also goes in with a button. The buttons keep the
              focus on the box, so the keyboard stays up between questions. */}
          <div className="mt-6 flex flex-wrap items-center gap-2 sm:flex-nowrap sm:gap-3">
            <div className="relative min-w-0 basis-full sm:flex-1 sm:basis-auto">
              <input
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') answer(false);
                  if (e.key === 'Escape') answer(true);
                }}
                inputMode="decimal"
                autoComplete="off"
                enterKeyHint="done"
                aria-label="Your estimate"
                placeholder="Estimate…"
                className="tabular w-full rounded-2xl border border-line bg-surface px-5 py-4 pr-28 font-mono text-2xl text-ink outline-none focus:border-brand"
              />
              <span className="pointer-events-none absolute top-1/2 right-4 -translate-y-1/2 text-sm font-semibold text-muted">{q.unit}</span>
            </div>
            {touch &&
              EXTRA_KEYS.map((k) => (
                <Button key={k.types} variant="secondary" className="flex-1 px-2! font-mono text-base! sm:flex-none sm:px-4!" onMouseDown={keepFocus} onClick={() => type(k.types)} aria-label={k.name}>
                  {k.label}
                </Button>
              ))}
            <div className="flex basis-full gap-2 sm:contents">
              <Button variant="primary" size="lg" className="flex-1 px-4! sm:flex-none" onMouseDown={keepFocus} onClick={() => press(false)} disabled={tryEvaluate(input) === null} title="Submit (Enter)">
                <CornerDownLeft className="h-5 w-5" /> <span className="sm:sr-only">Submit</span>
              </Button>
              <Button variant="ghost" size="lg" className="px-4! sm:px-6!" onMouseDown={keepFocus} onClick={() => press(true)} title="Skip (Esc)">
                <SkipForward className="h-5 w-5" /> Skip
              </Button>
            </div>
          </div>
          <p className="mt-2 text-xs text-muted">Within {Math.round(NAPKIN_TOLERANCE * 100)}% counts. You can type expressions like 6*7*1000 or 4.2e22{touch ? ' (the ×10ⁿ key types the e)' : ''}.</p>
          {last && (
            <div className={cn('animate-rise mt-4 rounded-2xl border px-4 py-3 text-sm', last.correct ? 'border-emerald-400/40 bg-emerald-500/[0.06] text-good-ink' : 'border-line text-muted')}>
              <b>{last.correct ? 'Close enough.' : last.given === null ? 'Skipped.' : `You said ${niceNumber(last.given)}.`}</b> Reference ≈ {niceNumber(last.q.answer)} {last.q.unit}. {last.q.explanation}
            </div>
          )}
          <div className="mt-4 flex justify-center gap-6 text-sm text-muted tabular">
            <span>✅ {correct}</span>
            <span>❌ {wrong}</span>
            <span>⏭ {skipped}</span>
          </div>
          <div className="mt-4 text-center">
            <Button variant="ghost" size="sm" onClick={() => finish(results)}>
              End session
            </Button>
          </div>
        </Card>
      )}

      {phase === 'done' && (
        <Card className="p-8">
          <div className="flex flex-wrap items-center gap-6">
            <Mascot size={110} mood={correct >= 14 ? 'cheer' : 'happy'} />
            <div className="flex-1">
              <div className="text-sm font-semibold text-muted">
                {cfg.label} · {level === 'hard' ? 'from memory' : 'rules given'}
              </div>
              <div className="font-display text-5xl font-bold text-gradient">{correct}</div>
              <div className="text-muted">{correct >= (best[mode] ?? -Infinity) && correct > 0 ? 'New personal best! 🎉' : `Personal best: ${best[mode]}`}</div>
            </div>
            <Button variant="primary" size="lg" onClick={start}>
              <RotateCcw className="h-5 w-5" /> Play again
            </Button>
          </div>
          <div className="mt-6 grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Within 25%" value={correct} tone="good" />
            <Stat label="Too far off" value={wrong} tone="bad" />
            <Stat label="Skipped" value={skipped} />
            <Stat label="Avg. time" value={`${results.length ? Math.round(results.reduce((s, r) => s + r.ms, 0) / results.length / 1000) : 0}s`} />
          </div>
          {byKind.length > 0 && (
            <div className="mt-6 overflow-hidden rounded-2xl border border-line">
              <table className="w-full text-sm tabular">
                <thead className="bg-surface-2 text-left text-muted">
                  <tr>
                    <th className="px-4 py-2">Topic</th>
                    <th className="px-4 py-2">Within 25%</th>
                  </tr>
                </thead>
                <tbody>
                  {byKind.map(([k, v]) => (
                    <tr key={k} className="border-t border-line">
                      <td className="px-4 py-2 text-ink">{k}</td>
                      <td className="px-4 py-2 text-ink">
                        {v.ok}/{v.n}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {results.some((r) => !r.correct) && (
            <div className="mt-6 space-y-2">
              <div className="text-sm font-semibold text-muted">Review the misses</div>
              {results
                .filter((r) => !r.correct)
                .slice(0, 10)
                .map((r, i) => (
                  <div key={i} className="rounded-xl border border-line px-3 py-2 text-sm">
                    <div className="text-ink">{r.q.text}</div>
                    <div className="mt-1 text-muted">
                      You: <span className="font-mono">{r.given === null ? '—' : niceNumber(r.given)}</span> · Reference: <span className="font-mono text-good-ink">{niceNumber(r.q.answer)}</span> {r.q.unit}. {r.q.explanation}
                    </div>
                  </div>
                ))}
            </div>
          )}
        </Card>
      )}
    </div>
  );
}
