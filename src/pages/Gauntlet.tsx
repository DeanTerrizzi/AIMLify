import { useEffect, useMemo, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, Flame, Heart, Play, RotateCcw, Swords, Timer } from 'lucide-react';
import { Mascot } from '@/components/Mascot';
import { Badge, Button, Card, PageHeader, ProgressBar, Stat } from '@/components/ui';
import { gauntletQuestion, type GauntletQuestion } from '@/lib/drills';
import { DEFAULT_TOLERANCE, isClose, tryEvaluate } from '@/lib/expr';
import { celebrate, playSound } from '@/lib/fx';
import { useInterval } from '@/lib/hooks';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

const LIVES = 3;
const SECONDS = 30;

interface Miss {
  q: GauntletQuestion;
  given: string;
}

export function Gauntlet() {
  const record = useProgress((s) => s.recordGauntlet);
  const stats = useProgress((s) => s.drills.gauntlet);
  const [phase, setPhase] = useState<'ready' | 'play' | 'reveal' | 'done'>('ready');
  const [rng, setRng] = useState(() => new Random());
  const [q, setQ] = useState<GauntletQuestion | null>(null);
  const [input, setInput] = useState('');
  const [lives, setLives] = useState(LIVES);
  const [score, setScore] = useState(0);
  const [streak, setStreak] = useState(0);
  const [bestStreak, setBestStreak] = useState(0);
  const [answered, setAnswered] = useState(0);
  const [correct, setCorrect] = useState(0);
  const [left, setLeft] = useState(SECONDS);
  const [flash, setFlash] = useState<'right' | 'wrong' | null>(null);
  const [misses, setMisses] = useState<Miss[]>([]);
  const inputRef = useRef<HTMLInputElement>(null);
  const multiplier = 1 + Math.floor(streak / 5);

  useEffect(() => {
    if (phase === 'play') inputRef.current?.focus();
  }, [phase, q]);

  const nextQuestion = (r: Random, sc: number) => {
    setQ(gauntletQuestion(r, sc));
    setInput('');
    setLeft(SECONDS);
  };

  const start = () => {
    const r = new Random();
    setRng(r);
    setLives(LIVES);
    setScore(0);
    setStreak(0);
    setBestStreak(0);
    setAnswered(0);
    setCorrect(0);
    setMisses([]);
    nextQuestion(r, 0);
    setPhase('play');
  };

  const finish = (finalScore: number, finalBest: number) => {
    setPhase('done');
    record(finalScore, finalBest);
    playSound('complete');
    if (finalScore > stats.best && finalScore > 0) celebrate('big');
  };

  const submit = (timedOut = false) => {
    if (phase !== 'play' || !q) return;
    const v = timedOut ? null : tryEvaluate(input);
    if (!timedOut && v === null) return;
    const ok = v !== null && isClose(v, q.answer, { ...DEFAULT_TOLERANCE, abs: 1e-4 });
    setAnswered((n) => n + 1);
    if (ok) {
      const gained = multiplier;
      const newStreak = streak + 1;
      setScore((s) => s + gained);
      setCorrect((n) => n + 1);
      setStreak(newStreak);
      setBestStreak((b) => Math.max(b, newStreak));
      setFlash('right');
      playSound('correct');
      setTimeout(() => setFlash(null), 300);
      nextQuestion(rng, score + gained);
    } else {
      setStreak(0);
      setLives((l) => l - 1);
      setMisses((m) => [...m, { q, given: timedOut ? '(time ran out)' : input }]);
      setFlash('wrong');
      playSound('wrong');
      setPhase('reveal');
    }
  };

  const continueAfterReveal = () => {
    setFlash(null);
    if (lives <= 0) finish(score, bestStreak);
    else {
      nextQuestion(rng, score);
      setPhase('play');
    }
  };

  useInterval(() => setLeft((l) => Math.max(0, l - 1)), phase === 'play' ? 1000 : null);

  useEffect(() => {
    if (phase === 'play' && left === 0) submit(true);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [left, phase]);

  useEffect(() => {
    if (phase !== 'reveal') return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Enter') continueAfterReveal();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  });

  const accuracy = answered ? Math.round((correct / answered) * 100) : 0;
  const hearts = useMemo(() => Array.from({ length: LIVES }, (_, i) => i < lives), [lives]);

  return (
    <div className="mx-auto max-w-4xl">
      <Link to="/interview" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Interview prep
      </Link>
      <PageHeader title="Metrics & Probability Gauntlet" subtitle="Rapid-fire precision, recall, F1, AUC, Bayes, entropy and probability questions: the quick calculations ML and data-science interviewers ask. Three lives, thirty seconds each, and a multiplier that grows with your streak." icon={<Swords className="h-7 w-7" />} />

      {phase === 'ready' && (
        <Card className="flex flex-wrap items-center gap-8 p-8">
          <Mascot size={130} mood="think" />
          <div className="min-w-0 flex-1 space-y-3 text-ink-soft">
            <ul className="list-disc space-y-1 pl-5 text-sm">
              <li>Answer with a fraction, a decimal or an expression: <b className="text-ink">5/36</b>, <b className="text-ink">0.1389</b> and <b className="text-ink">ln(4)</b> all work.</li>
              <li>Every five correct answers in a row adds +1 to the points per answer.</li>
              <li>A wrong answer or running out of time costs a life. Questions get harder as your score climbs.</li>
            </ul>
            <div className="flex flex-wrap gap-2">
              <Badge tone="brand">Best score: {stats.best}</Badge>
              <Badge tone="warn">
                <Flame className="h-3 w-3" /> Best streak: {stats.bestStreak}
              </Badge>
            </div>
            <Button variant="primary" size="lg" onClick={start}>
              <Play className="h-5 w-5" /> Enter the gauntlet
            </Button>
          </div>
        </Card>
      )}

      {(phase === 'play' || phase === 'reveal') && q && (
        <Card className="p-8">
          <div className="mb-5 flex flex-wrap items-center gap-4">
            <div className="flex gap-1" aria-label={`${lives} lives left`}>
              {hearts.map((alive, i) => (
                <Heart key={i} className={cn('h-6 w-6 transition-all', alive ? 'text-rose-500' : 'text-line-strong')} fill={alive ? 'currentColor' : 'none'} />
              ))}
            </div>
            <Badge tone="brand">Score {score}</Badge>
            <Badge tone={streak >= 5 ? 'warn' : 'neutral'}>
              <Flame className="h-3 w-3" /> Streak {streak}
            </Badge>
            {multiplier > 1 && <Badge tone="good">×{multiplier} points</Badge>}
            <span className="ml-auto inline-flex items-center gap-1.5 text-sm font-semibold text-muted tabular">
              <Timer className="h-4 w-4" /> {left}s
            </span>
          </div>
          <ProgressBar value={left / SECONDS} barClassName={left <= 8 ? 'bg-gradient-to-r from-rose-500 to-orange-500' : undefined} />
          <div className={cn('mt-6 rounded-3xl border-2 p-8 transition-colors', flash === 'right' ? 'border-emerald-400 bg-emerald-500/10' : flash === 'wrong' ? 'border-rose-400 bg-rose-500/10' : 'border-line bg-surface-2/40')}>
            <div className="mb-2 text-xs font-bold tracking-widest text-faint uppercase">Level {q.level}</div>
            <div className="font-display text-2xl leading-snug font-semibold text-ink">{q.text}</div>
          </div>

          {phase === 'play' ? (
            <div className="mt-6 flex flex-col gap-3 sm:flex-row sm:items-center">
              <input
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => e.key === 'Enter' && submit(false)}
                placeholder="e.g. 5/36"
                className="tabular w-full min-w-0 rounded-2xl border border-line bg-surface px-5 py-4 text-center font-mono text-2xl text-ink outline-none focus:border-brand sm:flex-1"
              />
              <Button variant="primary" size="lg" onClick={() => submit(false)} disabled={tryEvaluate(input) === null}>
                Submit
              </Button>
            </div>
          ) : (
            <div className="animate-rise mt-6 rounded-2xl border border-rose-400/40 bg-rose-500/[0.07] p-5">
              <div className="font-semibold text-bad-ink">
                Answer: <span className="font-mono">{q.display}</span> {lives > 0 ? `— ${lives} ${lives === 1 ? 'life' : 'lives'} left` : '— out of lives!'}
              </div>
              <p className="mt-1 text-sm text-ink-soft">{q.explanation}</p>
              <Button variant="primary" className="mt-3" onClick={continueAfterReveal}>
                {lives > 0 ? 'Next question' : 'See results'} <span className="text-xs opacity-70">(Enter)</span>
              </Button>
            </div>
          )}
        </Card>
      )}

      {phase === 'done' && (
        <div className="space-y-5">
          <Card className="flex flex-wrap items-center gap-6 p-8">
            <Mascot size={110} mood={score >= stats.best && score > 0 ? 'cheer' : 'happy'} />
            <div className="min-w-0 flex-1">
              <div className="text-sm text-muted">Final score</div>
              <div className="font-display text-5xl font-bold text-gradient">{score}</div>
              <div className="text-muted">{score >= stats.best && score > 0 ? 'New personal best! 🎉' : `Personal best: ${stats.best}`}</div>
            </div>
            <Button variant="primary" size="lg" onClick={start}>
              <RotateCcw className="h-5 w-5" /> Run it again
            </Button>
          </Card>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Questions answered" value={answered} />
            <Stat label="Accuracy" value={`${accuracy}%`} />
            <Stat label="Best streak" value={bestStreak} tone="brand" />
            <Stat label="Lives used" value={LIVES - Math.max(0, lives)} />
          </div>
          {misses.length > 0 && (
            <Card className="p-6">
              <div className="mb-3 font-display text-lg font-bold text-ink">Review your misses</div>
              <div className="space-y-3">
                {misses.map((m, i) => (
                  <div key={i} className="rounded-xl border border-line p-3 text-sm">
                    <div className="text-ink">{m.q.text}</div>
                    <div className="mt-1 text-muted">
                      You: <span className="font-mono">{m.given || '—'}</span> · Answer: <span className="font-mono text-good-ink">{m.q.display}</span> — {m.q.explanation}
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
