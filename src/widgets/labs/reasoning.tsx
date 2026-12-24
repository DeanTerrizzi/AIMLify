import { useMemo, useState } from 'react';
import { Bars, C, Dots, Line, Plot, VLine, nearestIndex } from '@/components/charts';
import { Segmented, Slider, Stat } from '@/components/ui';
import { fmt, pct, plural } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { WRONG_ANSWERS, average, coverage, credits, drawSample, drawVerdicts, questionRates, simulate, tally, type Verifier } from '@/lib/ml/testtime';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { ChartCard, LabFrame, Note, RerollButton, type WidgetProps } from '../common';

/* --------------------- Sampling many answers and choosing one --------------------- */

const QUESTIONS = 2000;
const NS = [1, 2, 4, 8, 16, 32, 64, 128, 256];
/** The verifier passes 90% of right answers, as in the lesson's example. */
const ACCEPTS = 0.9;
const LETTERS = ['right', 'A', 'B', 'C', 'D', 'E'];

const METHODS = [
  { id: 'best', label: 'best of N', color: C.blue },
  { id: 'vote', label: 'majority vote', color: C.orange },
  { id: 'both', label: 'vote among passing', color: C.aqua },
] as const;

export function TestTimeLab(props: WidgetProps) {
  const [chance, setChance] = useState(0.3);
  const [mixed, setMixed] = useState(false);
  const [common, setCommon] = useState(0.5);
  const [fooled, setFooled] = useState(0.05);
  const [repeated, setRepeated] = useState(false);
  const [power, setPower] = useState(4);
  const [seed, reroll] = useSeed(1);

  const n = 2 ** power;
  const verifier: Verifier = useMemo(() => ({ accepts: ACCEPTS, fooled }), [fooled]);
  const rates = useMemo(() => questionRates(chance, mixed, QUESTIONS, new Random(7)), [chance, mixed]);
  const curves = useMemo(() => simulate(rates, { verifier, common, repeated }, NS, new Random(11)), [rates, verifier, common, repeated]);
  const any = useMemo(() => NS.map((k) => average(rates, (p) => coverage(p, k))), [rates]);

  // One question up close: its samples are drawn once, and N decides how many of them count.
  const question = useMemo(() => {
    const r = new Random(seed);
    const p = questionRates(chance, mixed, 1, r)[0];
    const verdicts = drawVerdicts(verifier, r);
    return { p, samples: Array.from({ length: NS[NS.length - 1] }, () => drawSample(p, common, verifier, r, repeated ? verdicts : undefined)) };
  }, [seed, chance, mixed, common, verifier, repeated]);
  const t = tally(question.samples.slice(0, n));
  const earned = credits(t);
  const passes = t.passed.reduce((a, b) => a + b, 0);
  /** What a vote over these counts settles on, in words. */
  const verdict = (votes: readonly number[]) => {
    const top = Math.max(...votes);
    const leaders = votes.flatMap((v, i) => (v === top ? [LETTERS[i]] : []));
    if (leaders.length === 1) return leaders[0] === 'right' ? 'picks the right answer' : `picks ${leaders[0]}`;
    return `ties ${leaders.join(' with ')}`;
  };

  const at = (xs: readonly number[]) => xs[power];
  const logs = NS.map((_, i) => i);
  const most = Math.max(...t.votes);
  const plotH = props.compact ? 250 : 300;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="One sample" value={pct(chance, 0)} sub="right on average" />
          {METHODS.map((m) => (
            <Stat key={m.id} label={m.label[0].toUpperCase() + m.label.slice(1)} value={pct(at(curves[m.id]), 0)} sub={`with ${plural(n, 'sample')}`} tone={at(curves[m.id]) >= 0.9 ? 'good' : at(curves[m.id]) < chance - 0.03 ? 'bad' : undefined} />
          ))}
        </>
      }
      controls={
        <>
          <Slider label="Samples per question (N)" value={power} min={0} max={NS.length - 1} onChange={setPower} format={(v) => String(2 ** v)} />
          <Slider label="Chance that a sample is right" value={chance} min={0.05} max={0.9} step={0.05} onChange={setChance} format={(v) => pct(v, 0)} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Questions</div>
            <Segmented size="sm" value={mixed ? 'mixed' : 'same'} onChange={(v: string) => setMixed(v === 'mixed')} options={[{ value: 'same', label: 'All as hard' }, { value: 'mixed', label: 'Easy and hard' }]} />
          </div>
          <Slider label="Wrong answers that agree" value={common} min={0.2} max={1} step={0.1} onChange={setCommon} format={(v) => pct(v, 0)} hint="The share of wrong samples that all make the same mistake, answer A." />
          <Slider label="Wrong answers that pass the check" value={fooled} min={0} max={0.5} step={0.05} onChange={setFooled} format={(v) => pct(v, 0)} hint="The verifier's false-positive rate." />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">The verifier’s mistakes</div>
            <Segmented size="sm" value={repeated ? 'repeated' : 'random'} onChange={(v: string) => setRepeated(v === 'repeated')} options={[{ value: 'random', label: 'Random' }, { value: 'repeated', label: 'Repeated' }]} />
            <p className="mt-1.5 text-xs text-muted">{repeated ? 'The same answer always gets the same verdict, as with a fixed set of unit tests.' : 'Every sample is judged afresh, so an answer can pass once and fail the next time.'}</p>
          </div>
        </>
      }
      actions={<RerollButton onClick={reroll} label="Another question" />}
    >
      <ChartCard title={`Accuracy over ${QUESTIONS.toLocaleString('en-US')} questions`}>
        <Plot
          height={plotH}
          xDomain={[-0.15, NS.length - 0.85]}
          yDomain={[0, 1.03]}
          xLabel="samples per question (N)"
          xTickValues={logs}
          xFormat={(v) => String(2 ** v)}
          yFormat={(v) => pct(v, 0)}
          legend={[...METHODS.map((m) => ({ label: m.label, color: m.color })), { label: 'at least one sample is right', color: C.muted, dashed: true }]}
          crosshair={(x) => {
            const i = nearestIndex(logs, x);
            return {
              x: i,
              title: plural(NS[i], 'sample'),
              rows: [{ label: 'at least one right', value: pct(any[i], 0), color: C.muted }, ...METHODS.map((m) => ({ label: m.label, value: pct(curves[m.id][i], 0), color: m.color }))],
            };
          }}
        >
          {(s) => (
            <>
              <VLine s={s} x={power} label={`N = ${n}`} labelY={s.h - 6} />
              <Line s={s} points={any.map((y, i) => [i, y] as const)} color={C.muted} dashed />
              {METHODS.map((m) => (
                <Line key={m.id} s={s} points={curves[m.id].map((y, i) => [i, y] as const)} color={m.color} />
              ))}
              {METHODS.map((m) => (
                <Dots key={m.id} s={s} points={[[power, at(curves[m.id])]]} color={m.color} r={4.5} />
              ))}
            </>
          )}
        </Plot>
        <p className="mt-1 text-xs text-muted">The dashed line is the most that any method could reach by choosing among the samples. The gap below it is the cost of not knowing which one is right.</p>
      </ChartCard>
      <ChartCard title={`One question, ${plural(n, 'sample')}`} right={<span className="text-xs text-muted">{mixed ? `this one: ${pct(question.p, question.p < 0.1 ? 1 : 0)} per sample` : undefined}</span>}>
        <div className="grid gap-4 md:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)] md:items-center">
          <Plot
            height={190}
            xDomain={[-0.6, WRONG_ANSWERS + 0.6]}
            yDomain={[0, Math.max(4, most * 1.12)]}
            xTickValues={LETTERS.map((_, i) => i)}
            xFormat={(v) => LETTERS[Math.round(v)] ?? ''}
            yFormat={(v) => (Number.isInteger(v) ? String(v) : '')}
            yLabel="samples"
            legend={[
              { label: 'all samples', color: C.muted, kind: 'box' },
              { label: 'passed the check', color: C.aqua, kind: 'box' },
            ]}
            crosshair={(x) => {
              const i = Math.max(0, Math.min(WRONG_ANSWERS, Math.round(x)));
              return { x: i, title: i === 0 ? 'The right answer' : `Wrong answer ${LETTERS[i]}`, rows: [{ label: 'samples', value: String(t.votes[i]), color: C.muted }, { label: 'passed', value: String(t.passed[i]), color: C.aqua }] };
            }}
          >
            {(s) => (
              <>
                <Bars s={s} bars={t.votes.map((v, i) => ({ x0: i - 0.36, x1: i, y: v }))} color={C.muted} />
                <Bars s={s} bars={t.passed.map((v, i) => ({ x0: i, x1: i + 0.36, y: v }))} color={C.aqua} />
              </>
            )}
          </Plot>
          <dl className="space-y-2.5 text-sm">
            {[
              { id: 'vote', label: 'Majority vote', text: verdict(t.votes), credit: earned.vote },
              { id: 'best', label: 'Best of N', text: passes ? `picks 1 of ${plural(passes, 'passing sample')} at random` : 'nothing passed, so picks any sample', credit: earned.best },
              { id: 'both', label: 'Vote among passing', text: verdict(passes ? t.passed : t.votes), credit: earned.both },
            ].map((m) => (
              <div key={m.id} className="flex items-start gap-2">
                <span className="mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: METHODS.find((x) => x.id === m.id)!.color }} />
                <div className="min-w-0">
                  <dt className="font-semibold text-ink">{m.label}</dt>
                  <dd className="text-muted">
                    {m.text} · <span className={cn('font-semibold whitespace-nowrap', m.credit > 0.99 ? 'text-good-ink' : m.credit < 0.01 ? 'text-bad-ink' : 'text-ink-soft')}>{m.credit > 0.99 ? (m.id === 'best' && passes > 1 ? '✓ all right' : '✓ right') : m.credit < 0.01 ? (m.id === 'best' && passes > 1 ? '✗ all wrong' : '✗ wrong') : `right ${pct(m.credit, 0)} of the time`}</span>
                  </dd>
                </div>
              </div>
            ))}
          </dl>
        </div>
      </ChartCard>
      <Note>
        A simulation, not a real model. Each sample is right with the chance you set. A wrong one gives one of five wrong answers, and answer A is the mistake the model makes most. The verifier passes {pct(ACCEPTS, 0)} of right answers. “Easy and hard” spreads the questions out around the same average, so a few are nearly hopeless, which is why the dashed line then creeps up slowly instead of racing to 100%. Real samples from one model are also less independent than these. Every extra sample costs as much as the first, so N = {fmt(n, 0)} costs {plural(n, 'time', 'times')} as much as answering once.
      </Note>
    </LabFrame>
  );
}
