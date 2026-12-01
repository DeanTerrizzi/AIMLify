import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, ArrowRight, CircleCheck, CircleX, Play, RotateCcw, Stethoscope } from 'lucide-react';
import { C, extent, Line, Plot, VLine } from '@/components/charts';
import { Mascot } from '@/components/Mascot';
import { Badge, Button, Card, PageHeader, ProgressBar, Stat } from '@/components/ui';
import { DIAGNOSES, makeShift, type DiagnosisId, type DoctorCase } from '@/lib/doctor';
import { fmt } from '@/lib/format';
import { celebrate, playSound } from '@/lib/fx';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { useProgress } from '@/store/progress';

const SHIFT = 8;

function CaseChart({ c }: { c: DoctorCase }) {
  const values = [...c.train, ...(c.val ?? [])];
  const [lo, hi] = extent(values, 0.08, true);
  const legend = [{ label: 'Training loss', color: C.blue }, ...(c.val ? [{ label: 'Validation loss', color: C.orange }] : [])];
  return (
    <Plot
      height={250}
      xDomain={[0, c.steps.length - 1]}
      yDomain={[Math.max(0, lo), hi]}
      xLabel={c.xLabel}
      yLabel={c.yLabel}
      legend={legend}
      crosshair={(x) => {
        const i = Math.max(0, Math.min(c.train.length - 1, Math.round(x)));
        const rows = [{ label: 'train', value: fmt(c.train[i], 3), color: C.blue }];
        if (c.val && i < c.val.length) rows.push({ label: 'validation', value: fmt(c.val[i], 3), color: C.orange });
        return { x: i, title: `${c.xLabel.startsWith('Step') ? 'Step' : 'Epoch'} ${i}`, rows };
      }}
    >
      {(s) => (
        <>
          <Line s={s} xs={c.steps.slice(0, c.train.length)} ys={c.train} color={C.blue} />
          {c.val && <Line s={s} xs={c.steps.slice(0, c.val.length)} ys={c.val} color={C.orange} />}
          {c.crashedAt !== undefined && <VLine s={s} x={c.crashedAt} color={C.red} label="NaN" />}
        </>
      )}
    </Plot>
  );
}

export function TrainingDoctor() {
  const record = useProgress((s) => s.recordDoctor);
  const stats = useProgress((s) => s.doctor);
  const [phase, setPhase] = useState<'ready' | 'play' | 'done'>('ready');
  const [seed, setSeed] = useState(1);
  const [index, setIndex] = useState(0);
  const [picks, setPicks] = useState<DiagnosisId[]>([]);
  const cases = useMemo(() => makeShift(new Random(seed), SHIFT), [seed]);
  const c = cases[index];
  const picked = picks[index];
  const score = picks.filter((p, i) => p === cases[i]?.diagnosis).length;

  const start = () => {
    setSeed(Math.floor(Math.random() * 1e9));
    setIndex(0);
    setPicks([]);
    setPhase('play');
  };

  const choose = (d: DiagnosisId) => {
    if (picked) return;
    const ok = d === c.diagnosis;
    playSound(ok ? 'tick' : 'wrong');
    setPicks((p) => [...p, d]);
  };

  const next = () => {
    if (index + 1 < cases.length) {
      setIndex(index + 1);
      return;
    }
    setPhase('done');
    record(score, cases.length);
    playSound('complete');
    if (score === cases.length) celebrate('big');
  };

  return (
    <div className="mx-auto max-w-4xl">
      <Link to="/interview" className="mb-5 inline-flex items-center gap-1.5 text-sm font-semibold text-muted hover:text-ink">
        <ArrowLeft className="h-4 w-4" /> Interview prep
      </Link>
      <PageHeader
        title="Training Run Doctor"
        subtitle="Eight sick training runs walk in. Read the loss curves and the case notes, name the problem, then learn the fix. Debugging training is a core ML-engineering skill, and interviewers love to test it."
        icon={<Stethoscope className="h-7 w-7" />}
      />

      {phase === 'ready' && (
        <Card className="flex flex-wrap items-center gap-8 p-8">
          <Mascot size={130} mood="think" />
          <div className="min-w-0 flex-1 space-y-3 text-ink-soft">
            <ul className="list-disc space-y-1 pl-5 text-sm">
              <li>Each case shows training (and often validation) loss with a short note from the engineer who ran it.</li>
              <li>Pick the most likely diagnosis from four. Every case explains what gave it away and how to fix it.</li>
              <li>There are ten conditions to learn, from a learning rate that's too high to labels that don't match their inputs.</li>
            </ul>
            <div className="flex flex-wrap gap-2">
              <Badge tone="brand">Best shift: {stats.best}/{SHIFT}</Badge>
              <Badge>Shifts worked: {stats.games}</Badge>
              {stats.perfect > 0 && <Badge tone="good">Perfect shifts: {stats.perfect}</Badge>}
            </div>
            <Button variant="primary" size="lg" onClick={start}>
              <Play className="h-5 w-5" /> Start your shift
            </Button>
          </div>
        </Card>
      )}

      {phase === 'play' && c && (
        <Card className="p-5 sm:p-7">
          <div className="mb-4 flex items-center gap-4">
            <Badge tone="brand">
              Case {index + 1} of {cases.length}
            </Badge>
            <ProgressBar value={(index + (picked ? 1 : 0)) / cases.length} className="flex-1" />
            <span className="text-sm font-semibold text-muted tabular">✅ {score}</span>
          </div>
          <div className="text-xs font-bold tracking-widest text-faint uppercase">{c.context}</div>
          <p className="mt-1 mb-4 text-ink-soft">{c.note}</p>
          <CaseChart c={c} />
          <div className="mt-5 grid gap-2 sm:grid-cols-2">
            {c.options.map((d) => {
              const isRight = d === c.diagnosis;
              const chosen = picked === d;
              return (
                <button
                  key={d}
                  type="button"
                  aria-pressed={chosen}
                  disabled={Boolean(picked)}
                  onClick={() => choose(d)}
                  className={cn(
                    'rounded-2xl border-2 px-4 py-3 text-left text-sm font-semibold transition-colors',
                    !picked && 'border-line bg-surface hover:border-brand hover:bg-surface-2',
                    picked && isRight && 'border-emerald-400 bg-emerald-500/10 text-good-ink',
                    picked && chosen && !isRight && 'border-rose-400 bg-rose-500/10 text-bad-ink',
                    picked && !chosen && !isRight && 'border-line bg-surface opacity-60',
                  )}
                >
                  {DIAGNOSES[d].label}
                </button>
              );
            })}
          </div>
          {picked && (
            <div className="animate-rise mt-5 rounded-2xl border border-line bg-surface-2/50 p-4">
              <div className={cn('flex items-center gap-2 font-semibold', picked === c.diagnosis ? 'text-good-ink' : 'text-bad-ink')}>
                {picked === c.diagnosis ? <CircleCheck className="h-5 w-5" /> : <CircleX className="h-5 w-5" />}
                {picked === c.diagnosis ? 'Correct diagnosis.' : `It's “${DIAGNOSES[c.diagnosis].label}”.`}
              </div>
              <p className="mt-2 text-sm text-ink-soft">
                <b className="text-ink">The tell:</b> {DIAGNOSES[c.diagnosis].why}
              </p>
              <p className="mt-1 text-sm text-ink-soft">
                <b className="text-ink">The fix:</b> {DIAGNOSES[c.diagnosis].fix}
              </p>
              <div className="mt-4 flex justify-end">
                <Button variant="primary" onClick={next} autoFocus>
                  {index + 1 < cases.length ? 'Next case' : 'Finish shift'} <ArrowRight className="h-4 w-4" />
                </Button>
              </div>
            </div>
          )}
        </Card>
      )}

      {phase === 'done' && (
        <div className="space-y-5">
          <Card className="flex flex-wrap items-center gap-6 p-8">
            <Mascot size={110} mood={score === cases.length ? 'cheer' : 'happy'} />
            <div className="min-w-0 flex-1">
              <div className="text-sm text-muted">Correct diagnoses</div>
              <div className="font-display text-5xl font-bold text-gradient">
                {score}/{cases.length}
              </div>
              <div className="text-muted">{score === cases.length ? 'A perfect shift. The runs are in good hands. 🩺' : score >= 6 ? 'Strong shift.' : 'Review the cases below, then go again.'}</div>
            </div>
            <Button variant="primary" size="lg" onClick={start}>
              <RotateCcw className="h-5 w-5" /> New shift
            </Button>
          </Card>
          <div className="grid grid-cols-3 gap-3">
            <Stat label="This shift" value={`${score}/${cases.length}`} tone="brand" />
            <Stat label="Best shift" value={`${Math.max(stats.best, score)}/${SHIFT}`} />
            <Stat label="Shifts worked" value={stats.games} />
          </div>
          <Card className="p-6">
            <div className="mb-3 font-display text-lg font-bold text-ink">Case review</div>
            <div className="space-y-2 text-sm">
              {cases.map((k, i) => {
                const ok = picks[i] === k.diagnosis;
                return (
                  <div key={i} className="rounded-xl border border-line px-3 py-2">
                    <div className={cn('font-semibold', ok ? 'text-good-ink' : 'text-bad-ink')}>
                      {ok ? '✓' : '✗'} Case {i + 1}: {DIAGNOSES[k.diagnosis].label}
                    </div>
                    {!ok && picks[i] && <div className="text-muted">You said: {DIAGNOSES[picks[i]].label}</div>}
                    <div className="text-muted">Fix: {DIAGNOSES[k.diagnosis].fix}</div>
                  </div>
                );
              })}
            </div>
          </Card>
        </div>
      )}
    </div>
  );
}
