import { Pause, Play, RotateCcw } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { Bars, C, Dots, HLine, Line, Plot, VLine } from '@/components/charts';
import { Button, Segmented, Stat } from '@/components/ui';
import { compact, fmt } from '@/lib/format';
import { useInterval, useSeed } from '@/lib/hooks';
import {
  DISTS,
  KRR_NOISE,
  KRR_TRUTH,
  empiricalTail,
  fitKRR,
  heavyBallParams,
  krrData,
  nesterovParams,
  quadratic,
  rateFactor,
  rmse,
  runMethod,
  sampleMeans,
  samplesNeeded,
  sgdNoiseFloor,
  stepsToReach,
  tailBound,
  testRmse,
  type BoundKind,
  type Dist,
  type Iterate,
  type KernelKind,
  type Method,
} from '@/lib/ml/theory';
import { Random } from '@/lib/random';
import { normPdf } from '@/lib/stats';
import { ChartCard, LabFrame, Note, RerollButton, str, type WidgetProps } from '../common';

const SUPERSCRIPT: Record<string, string> = { '-': '⁻', '0': '⁰', '1': '¹', '2': '²', '3': '³', '4': '⁴', '5': '⁵', '6': '⁶', '7': '⁷', '8': '⁸', '9': '⁹' };
const sup = (n: number) => [...String(n)].map((c) => SUPERSCRIPT[c] ?? c).join('');

/** Tick label for an axis that plots log₁₀ values: −4 becomes 10⁻⁴. */
function powerLabel(v: number): string {
  const r = Math.round(v);
  if (Math.abs(v - r) > 1e-9) return '';
  if (r === 0) return '1';
  if (r === 1) return '10';
  return `10${sup(r)}`;
}

/** Ordinary notation between 0.01 and 1,000, otherwise 3.2×10⁻⁵. */
function sci(x: number): string {
  if (!Number.isFinite(x)) return '∞';
  if (x === 0) return '0';
  if (x >= 0.01 && x < 1000) return fmt(x, x < 0.1 ? 3 : 2);
  let e = Math.floor(Math.log10(x));
  let m = x / 10 ** e;
  if (m >= 9.95) {
    m /= 10;
    e += 1;
  }
  return `${fmt(m, 1)}×10${sup(e)}`;
}

/* ------------------------------------------------------------------ convergence */

const CONV_STEPS = 200;
const CONV_PER_TICK = 4;
const SGD_NOISE = 0.5;
const LOG_FLOOR = -12;
const LOG_TOP = 3;
const METHODS: Method[] = ['gd', 'heavy-ball', 'nesterov', 'sgd'];
const METHOD_COLORS: Record<Method, string> = { gd: C.blue, 'heavy-ball': C.orange, nesterov: C.green, sgd: C.magenta };
const METHOD_LABELS: Record<Method, string> = { gd: 'Gradient descent', 'heavy-ball': 'Heavy ball', nesterov: 'Nesterov', sgd: 'SGD' };
const METHOD_HINTS: Record<Method, string> = {
  gd: 'x ← x − η∇f(x), with the step size below.',
  'heavy-ball': 'Adds β times the previous step, with η and β tuned for this κ.',
  nesterov: 'Takes a step of 1/L from a look-ahead point, with β = (√κ − 1)/(√κ + 1).',
  sgd: 'Gradient descent with noise added to every gradient.',
};

type KappaChoice = '10' | '100' | '1000';
type StepChoice = '0.5' | '1' | 'best' | '1.9' | '2.05';

function stepMultiple(choice: StepChoice, kappa: number): number {
  return choice === 'best' ? (2 * kappa) / (kappa + 1) : Number(choice);
}

/** log₁₀ of the relative gap for the first `upto` steps, cut just below the chart's floor. */
function logSeries(run: readonly Iterate[], upto: number): [number, number][] {
  const out: [number, number][] = [];
  const g0 = run[0].gap;
  for (let t = 0; t <= Math.min(upto, run.length - 1); t++) {
    const y = Math.log10(Math.max(run[t].gap / g0, 1e-300));
    out.push([t, y]);
    if (y < LOG_FLOOR - 0.5) break;
  }
  return out;
}

/** Points on the contour ½(μu² + Lv²) = level. */
function ellipse(mu: number, L: number, level: number): [number, number][] {
  const a = Math.sqrt((2 * level) / mu);
  const b = Math.sqrt((2 * level) / L);
  return Array.from({ length: 121 }, (_, i) => {
    const th = (2 * Math.PI * i) / 120;
    return [a * Math.cos(th), b * Math.sin(th)] as [number, number];
  });
}

export function ConvergenceLab(props: WidgetProps) {
  const [kappaChoice, setKappa] = useState<KappaChoice>('100');
  const [method, setMethod] = useState<Method>(() => {
    const m = str(props, 'method', 'gd');
    return METHODS.includes(m as Method) ? (m as Method) : 'gd';
  });
  const [stepChoice, setStep] = useState<StepChoice>('1');
  const [seed, reroll] = useSeed(4);
  const [restarts, setRestarts] = useState(0);
  const [shown, setShown] = useState(0);
  const [playing, setPlaying] = useState(true);

  const kappa = Number(kappaChoice);
  const q = useMemo(() => quadratic(kappa), [kappa]);
  const mult = stepMultiple(stepChoice, kappa);
  const runs = useMemo(() => {
    const out = {} as Record<Method, Iterate[]>;
    for (const m of METHODS) out[m] = runMethod(q, m, { stepTimesL: mult, steps: CONV_STEPS, noise: SGD_NOISE, seed });
    return out;
  }, [q, mult, seed]);

  const key = `${kappaChoice}|${method}|${stepChoice}|${seed}|${restarts}`;
  useEffect(() => {
    setShown(0);
    setPlaying(true);
  }, [key]);

  useInterval(
    () => {
      const next = Math.min(CONV_STEPS, shown + CONV_PER_TICK);
      setShown(next);
      if (next >= CONV_STEPS) setPlaying(false);
    },
    playing ? 40 : null,
  );

  const run = runs[method];
  const t = Math.min(shown, run.length - 1);
  const rel = run[t].gap / run[0].gap;
  const rate = rateFactor(q, method, mult);
  const diverges = rate > 1;
  const reach = stepsToReach(run, 1e-6);
  const usesStep = method === 'gd' || method === 'sgd';
  const hb = heavyBallParams(q);
  const nest = nesterovParams(q);
  const finished = shown >= CONV_STEPS;

  const us = run.map((p) => p.u);
  const vmax = Math.max(...run.map((p) => Math.abs(p.v)));
  const vDom = vmax > 6 ? 1.5 : Math.max(0.45, 1.12 * vmax);
  const uLo = Math.max(-3, Math.min(-1.15, Math.min(...us) - 0.05));
  const uHi = Math.min(3, Math.max(0.35, Math.max(...us) + 0.05));
  const levels = Array.from({ length: 9 }, (_, k) => run[0].gap * 0.3 ** k);
  // A diverging path is cut just after it leaves the chart, so it doesn't fill the plot with zigzags.
  const path: [number, number][] = [];
  for (const p of run.slice(0, t + 1)) {
    path.push([p.u, p.v]);
    if (Math.abs(p.v) > vDom || p.u < uLo || p.u > uHi) break;
  }
  const stoppedEarly = run.length < CONV_STEPS + 1 && t === run.length - 1;
  const floor = method === 'sgd' ? Math.log10(sgdNoiseFloor(q, mult, SGD_NOISE) / run[0].gap) : null;
  const plotH = props.compact ? 240 : 280;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Loss gap" value={sci(rel)} sub={`after ${t} steps`} tone={rel <= 1e-6 ? 'good' : rel > 1 ? 'bad' : undefined} />
          <Stat label="Rate per step" value={fmt(rate, rate > 0.99 && rate < 1 ? 4 : 3)} sub={diverges ? 'the gap grows' : method === 'sgd' ? 'until the floor' : 'gap multiplier'} tone={diverges ? 'bad' : undefined} />
          <Stat label="Steps to 10⁻⁶" value={reach !== null ? String(reach) : diverges ? 'never' : method === 'sgd' ? 'never' : `> ${CONV_STEPS}`} sub="of the starting gap" tone={reach !== null ? 'good' : diverges ? 'bad' : undefined} />
          <Stat
            label="Step size"
            value={usesStep ? `${fmt(mult, mult > 1.99 && mult < 2 ? 3 : 2)}/L` : method === 'heavy-ball' ? `${fmt(hb.eta * q.L, 2)}/L` : '1/L'}
            sub={usesStep ? 'stable below 2/L' : `momentum β = ${fmt(method === 'heavy-ball' ? hb.beta : nest.beta, 2)}`}
            tone={usesStep && mult > 2 ? 'bad' : undefined}
          />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Condition number κ</div>
            <Segmented size="sm" value={kappaChoice} onChange={setKappa} options={[{ value: '10', label: '10' }, { value: '100', label: '100' }, { value: '1000', label: '1,000' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Method</div>
            <Segmented
              size="sm"
              value={method}
              onChange={setMethod}
              options={[
                { value: 'gd', label: 'GD' },
                { value: 'heavy-ball', label: 'Heavy ball' },
                { value: 'nesterov', label: 'Nesterov' },
                { value: 'sgd', label: 'SGD' },
              ]}
            />
            <p className="mt-1.5 text-xs text-muted">{METHOD_HINTS[method]}</p>
          </div>
          {usesStep && (
            <div>
              <div className="mb-1.5 text-sm font-semibold text-ink-soft">Step size η</div>
              <Segmented
                size="sm"
                value={stepChoice}
                onChange={setStep}
                options={[
                  { value: '0.5', label: '0.5/L' },
                  { value: '1', label: '1/L' },
                  { value: 'best', label: '2/(L + μ)' },
                  { value: '1.9', label: '1.9/L' },
                  { value: '2.05', label: '2.05/L' },
                ]}
              />
              <p className="mt-1.5 text-xs text-muted">Each step multiplies the error along a direction with curvature λ by 1 − ηλ, so η must stay below 2/L.</p>
            </div>
          )}
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => (finished ? setRestarts((r) => r + 1) : setPlaying((p) => !p))}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? 'Pause' : finished ? 'Replay' : 'Play'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setRestarts((r) => r + 1)} aria-label="Start again">
            <RotateCcw className="h-4 w-4" />
          </Button>
          {method === 'sgd' && <RerollButton onClick={reroll} label="New noise" />}
          <span className="text-sm text-ink-soft">{stoppedEarly ? `Diverged by step ${t}` : `Step ${t} of ${CONV_STEPS}`}</span>
        </>
      }
    >
      <ChartCard title="The path on the loss surface">
        <Plot
          height={plotH}
          xDomain={[uLo, uHi]}
          yDomain={[-vDom, vDom]}
          xLabel="flat direction (curvature μ = 1)"
          yFormat={(v) => fmt(v, Math.abs(v - Math.round(v)) < 1e-9 ? 0 : 1)}
          legend={[
            { label: METHOD_LABELS[method], color: METHOD_COLORS[method] },
            { label: 'contours of the loss', color: C.muted },
          ]}
        >
          {(s) => (
            <>
              {levels.map((lev, k) => (
                <Line key={k} s={s} points={ellipse(q.mu, q.L, lev)} color={C.muted} width={1} opacity={0.6} />
              ))}
              <Dots s={s} points={[[0, 0]]} color={C.yellow} r={3.5} ring={false} />
              <Line s={s} points={path} color={METHOD_COLORS[method]} width={2} />
              <Dots s={s} points={path.slice(-1)} color={METHOD_COLORS[method]} r={4.5} />
              <Dots s={s} points={path.slice(0, 1)} color={C.muted} r={4} />
            </>
          )}
        </Plot>
        <div className="mt-1 text-xs text-muted">
          The yellow dot is the minimum. The vertical axis is the steep direction, with curvature L = κ, so at large κ the contours squeeze into a narrow valley.
        </div>
      </ChartCard>
      <ChartCard title="Loss gap, relative to the start">
        <Plot
          height={220}
          xDomain={[0, CONV_STEPS]}
          yDomain={[LOG_FLOOR, LOG_TOP]}
          xLabel="step"
          yFormat={powerLabel}
          legend={[
            ...METHODS.map((m) => ({ label: METHOD_LABELS[m], color: METHOD_COLORS[m] })),
            { label: 'predicted rate', color: C.ink, dashed: true },
            ...(floor !== null ? [{ label: 'noise floor', color: C.magenta, dashed: true }] : []),
          ]}
        >
          {(s) => (
            <>
              {floor !== null && <HLine s={s} y={floor} color={C.magenta} />}
              <Line
                s={s}
                points={[
                  [0, 0],
                  [CONV_STEPS, CONV_STEPS * Math.log10(rate)],
                ]}
                color={C.ink}
                width={1.25}
                dashed
                opacity={0.6}
              />
              {METHODS.filter((m) => m !== method).map((m) => (
                <Line key={m} s={s} points={logSeries(runs[m], t)} color={METHOD_COLORS[m]} width={1.5} opacity={0.35} />
              ))}
              <Line s={s} points={logSeries(run, t)} color={METHOD_COLORS[method]} width={2.5} />
            </>
          )}
        </Plot>
        <div className="mt-1 text-xs text-muted">Faded lines show the other methods on the same problem. The dashed line falls at the predicted rate for the chosen method.</div>
      </ChartCard>
      <Note>
        The loss is f(u, v) = ½(u² + κv²), so the flat direction has curvature μ = 1 and the steep one L = κ. Every run starts at (−1, 0.4), where most of the loss sits in the steep direction. A step of 1/L removes that part at once and then crawls along the valley at 1 − 1/κ per step. The step 2/(L + μ) has the best worst-case rate, but it removes the steep part only slowly, so over 200 steps at κ = 1,000 it can trail 1/L. Heavy ball takes steps of almost 4/L, which gradient descent couldn’t survive; momentum keeps it stable, though the steep direction swings out before settling. SGD adds noise of standard deviation 0.5 to each gradient coordinate, so with a constant step it stalls at a noise floor, which is highest near 2/L.
      </Note>
    </LabFrame>
  );
}

/* ---------------------------------------------------------------- concentration */

const CONC_REPS = 4000;
const TAIL_FLOOR = -4;
const BOUNDS: BoundKind[] = ['chebyshev', 'hoeffding', 'bernstein', 'normal'];
const BOUND_COLORS: Record<BoundKind, string> = { chebyshev: C.violet, hoeffding: C.orange, bernstein: C.green, normal: C.ink };
const BOUND_LABELS: Record<BoundKind, string> = { chebyshev: 'Chebyshev', hoeffding: 'Hoeffding', bernstein: 'Bernstein', normal: 'Normal approx.' };
const DIST_HINTS: Record<Dist, string> = {
  coin: '0 or 1 with equal odds: the largest variance a variable in [0, 1] can have.',
  rare: '1 with probability 0.05, otherwise 0. Its variance is tiny, and only Bernstein uses that.',
  uniform: 'Any value in [0, 1], equally likely. Variance 1/12.',
  exponential: 'Unbounded, so Hoeffding and Bernstein don’t apply. Chebyshev still does.',
};

type NChoice = '10' | '100' | '1000';

interface Bin {
  x0: number;
  x1: number;
  y: number;
}

function histogramBins(means: Float64Array, n: number, discrete: boolean, lo: number, hi: number): { bins: Bin[]; width: number } {
  const total = means.length;
  if (discrete) {
    const group = Math.max(1, Math.ceil(((hi - lo) * n) / 40));
    const counts = new Map<number, number>();
    for (const m of means) {
      const k = Math.floor(Math.round(m * n) / group);
      counts.set(k, (counts.get(k) ?? 0) + 1);
    }
    const kLo = Math.floor((lo * n) / group);
    const kHi = Math.floor((hi * n) / group);
    const bins: Bin[] = [];
    for (let k = kLo; k <= kHi; k++) bins.push({ x0: (k * group - 0.5) / n, x1: ((k + 1) * group - 0.5) / n, y: (100 * (counts.get(k) ?? 0)) / total });
    return { bins, width: group / n };
  }
  const count = 40;
  const width = (hi - lo) / count;
  const counts = new Array<number>(count).fill(0);
  for (const m of means) {
    const k = Math.floor((m - lo) / width);
    if (k >= 0 && k < count) counts[k] += 1;
  }
  return { bins: counts.map((c, k) => ({ x0: lo + k * width, x1: lo + (k + 1) * width, y: (100 * c) / total })), width };
}

export function ConcentrationLab(props: WidgetProps) {
  const [dist, setDist] = useState<Dist>(() => {
    const d = str(props, 'dist', 'coin');
    return d in DISTS ? (d as Dist) : 'coin';
  });
  const [nChoice, setN] = useState<NChoice>('100');
  const [seed, reroll] = useSeed(7);

  const info = DISTS[dist];
  const n = Number(nChoice);
  const means = useMemo(() => sampleMeans(info, n, CONC_REPS, new Random(seed * 13 + n)), [info, n, seed]);
  const sd = Math.sqrt(info.variance / n);
  const support: [number, number] = info.range ?? [0, Infinity];
  const lo = Math.max(support[0], info.mean - 4.5 * sd);
  const hi = Math.min(support[1], info.mean + 4.5 * sd);
  const { bins, width } = useMemo(() => histogramBins(means, n, info.discrete, lo, hi), [means, n, info, lo, hi]);
  const xLo = Math.min(lo, ...bins.map((b) => b.x0));
  const xHi = Math.max(hi, ...bins.map((b) => b.x1));
  const curve = Array.from({ length: 161 }, (_, i) => {
    const x = xLo + ((xHi - xLo) * i) / 160;
    return [x, (100 * width * normPdf((x - info.mean) / sd)) / sd] as [number, number];
  });
  const yTop = 1.12 * Math.max(...bins.map((b) => b.y), ...curve.map((p) => p[1]));

  const tMax = 4.5 * sd;
  const ts = Array.from({ length: 121 }, (_, i) => (tMax * i) / 120);
  const empirical: [number, number][] = [];
  for (const t of ts) {
    const p = empiricalTail(means, info.mean, t);
    if (p <= 0) break;
    empirical.push([t, Math.log10(p)]);
  }
  const boundLines = BOUNDS.map((kind) => ({
    kind,
    points: ts.flatMap((t) => {
      const p = tailBound(kind, info, n, t);
      return p === null ? [] : [[t, Math.log10(Math.max(p, 1e-12))] as [number, number]];
    }),
  })).filter((b) => b.points.length > 0);

  const needed = BOUNDS.map((kind) => ({ kind, value: samplesNeeded(kind, info, info.accuracy, 0.05) }));
  const rigorous = needed.filter((x) => x.kind !== 'normal' && x.value !== null).map((x) => x.value as number);
  const best = Math.min(...rigorous);
  const accuracy = `±${fmt(info.accuracy, 2)}`;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          {needed.map(({ kind, value }) => (
            <Stat
              key={kind}
              label={BOUND_LABELS[kind]}
              value={value === null ? '–' : value.toLocaleString('en-US')}
              sub={value === null ? 'needs bounded range' : kind === 'normal' ? `estimate for ${accuracy}` : `samples for ${accuracy}`}
              tone={kind !== 'normal' && value === best ? 'good' : undefined}
            />
          ))}
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Distribution</div>
            <Segmented
              size="sm"
              value={dist}
              onChange={setDist}
              options={[
                { value: 'coin', label: 'Fair coin' },
                { value: 'rare', label: 'Rare event' },
                { value: 'uniform', label: 'Uniform' },
                { value: 'exponential', label: 'Exponential' },
              ]}
            />
            <p className="mt-1.5 text-xs text-muted">{DIST_HINTS[dist]}</p>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Draws per mean, n</div>
            <Segmented size="sm" value={nChoice} onChange={setN} options={[{ value: '10', label: '10' }, { value: '100', label: '100' }, { value: '1000', label: '1,000' }]} />
            <p className="mt-1.5 text-xs text-muted">The stats show how many draws each bound needs for the mean to be within {accuracy} with 95% confidence.</p>
          </div>
        </>
      }
      actions={<RerollButton onClick={reroll} label="New draws" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Sample means">
          <Plot
            height={props.compact ? 220 : 250}
            xDomain={[xLo, xHi]}
            yDomain={[0, yTop]}
            xLabel={`mean of ${n.toLocaleString('en-US')} draws`}
            yFormat={(v) => `${fmt(v, yTop < 5 ? 1 : 0)}%`}
            legend={[
              { label: 'simulated', color: C.aqua, kind: 'box' },
              { label: 'normal approximation', color: C.ink },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={bins} color={C.aqua} gap={bins.length > 30 ? 0.5 : 1} radius={2} />
                <Line s={s} points={curve} color={C.ink} width={1.5} />
                <VLine s={s} x={info.mean} label="μ" />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">
            {CONC_REPS.toLocaleString('en-US')} means of {n.toLocaleString('en-US')} draws each. Their standard error is σ/√n = {fmt(sd, sd < 0.01 ? 4 : 3)}.
          </div>
        </ChartCard>
        <ChartCard title="How often the mean strays by t or more">
          <Plot
            height={props.compact ? 220 : 250}
            xDomain={[0, tMax]}
            yDomain={[TAIL_FLOOR, 0.2]}
            xLabel="distance t from μ"
            yFormat={powerLabel}
            legend={[{ label: 'simulated', color: C.aqua }, ...boundLines.map((b) => ({ label: BOUND_LABELS[b.kind], color: BOUND_COLORS[b.kind], dashed: b.kind === 'normal' }))]}
          >
            {(s) => (
              <>
                {boundLines.map((b) => (
                  <Line key={b.kind} s={s} points={b.points} color={BOUND_COLORS[b.kind]} width={b.kind === 'normal' ? 1.25 : 2} dashed={b.kind === 'normal'} opacity={b.kind === 'normal' ? 0.7 : 1} />
                ))}
                <Line s={s} points={empirical} color={C.aqua} width={2.5} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">The three bounds hold for every n and must stay above the simulated line. The normal approximation is only a large-n estimate.</div>
        </ChartCard>
      </div>
      <Note>
        Each simulation draws {CONC_REPS.toLocaleString('en-US')} independent sample means. Chebyshev uses only the variance and decays like 1/(nt²). Hoeffding uses only the range and decays like a Gaussian, but treats every variable in [0, 1] as if it had variance ¼. Bernstein uses the true variance as well as a bound on |X − μ|, so it wins for the rare event, whose variance is 0.0475. With 4,000 means, the simulated line can only reach probabilities down to about 1 in 4,000. Small n shows where the normal approximation fails: the rare event with n = 10 is far from bell-shaped.
      </Note>
    </LabFrame>
  );
}

/* -------------------------------------------------------------------- kernels */

const KRR_N = 30;
const SPECTRUM_FLOOR = -16;
type EllChoice = '0.02' | '0.1' | '0.5';
type LambdaChoice = '1e-6' | '1e-3' | '1e-1';
const KERNEL_HINTS: Record<KernelKind, string> = {
  gaussian: 'exp(−(x − x′)²/2ℓ²). Its functions are extremely smooth.',
  laplace: 'exp(−|x − x′|/ℓ). Its functions can have kinks.',
};

export function KernelsLab(props: WidgetProps) {
  const [kind, setKind] = useState<KernelKind>(() => (str<string>(props, 'kernel', 'gaussian') === 'laplace' ? 'laplace' : 'gaussian'));
  const [ell, setEll] = useState<EllChoice>('0.1');
  const [lambda, setLambda] = useState<LambdaChoice>('1e-3');
  const [seed, reroll] = useSeed(11);

  const data = useMemo(() => krrData(KRR_N, new Random(seed)), [seed]);
  const fit = useMemo(() => fitKRR(kind, data.xs, data.ys, Number(ell), Number(lambda)), [kind, data, ell, lambda]);
  const curve = useMemo(() => Array.from({ length: 301 }, (_, i) => [i / 300, fit.predict(i / 300)] as [number, number]), [fit]);
  const truth = useMemo(() => Array.from({ length: 201 }, (_, i) => [i / 200, KRR_TRUTH(i / 200)] as [number, number]), []);
  const train = rmse(data.xs.map((x, i) => fit.predict(x) - data.ys[i]));
  const test = testRmse(fit);
  const alphaMax = Math.max(0.5, ...fit.alpha.map(Math.abs));
  const threshold = Math.log10(fit.shrink);
  const spectrum = fit.eigenvalues.map((m, i) => [i + 1, Math.max(SPECTRUM_FLOOR, Math.log10(Math.max(m, 1e-300)))] as [number, number]);
  const kept = spectrum.filter((p) => p[1] > threshold);
  const dropped = spectrum.filter((p) => p[1] <= threshold);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Training RMSE" value={fmt(train, 2)} sub={`noise level ${fmt(KRR_NOISE, 2)}`} tone={train < 0.5 * KRR_NOISE ? 'bad' : undefined} />
          <Stat label="Test RMSE" value={fmt(test, 2)} sub="vs the true curve" tone={test < 0.25 ? 'good' : test > 0.5 ? 'bad' : undefined} />
          <Stat label="Effective df" value={fmt(fit.df, 1)} sub={`of ${KRR_N} points`} />
          <Stat label="RKHS norm" value={fit.rkhsNorm < 100 ? fmt(fit.rkhsNorm, fit.rkhsNorm < 10 ? 2 : 1) : compact(fit.rkhsNorm)} sub="‖f‖ of the fit" />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Kernel</div>
            <Segmented size="sm" value={kind} onChange={setKind} options={[{ value: 'gaussian', label: 'Gaussian' }, { value: 'laplace', label: 'Laplace' }]} />
            <p className="mt-1.5 text-xs text-muted">{KERNEL_HINTS[kind]}</p>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Length-scale ℓ</div>
            <Segmented size="sm" value={ell} onChange={setEll} options={[{ value: '0.02', label: '0.02' }, { value: '0.1', label: '0.1' }, { value: '0.5', label: '0.5' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Regularisation λ</div>
            <Segmented size="sm" value={lambda} onChange={setLambda} options={[{ value: '1e-6', label: '10⁻⁶' }, { value: '1e-3', label: '10⁻³' }, { value: '1e-1', label: '10⁻¹' }]} />
            <p className="mt-1.5 text-xs text-muted">The fit keeps directions whose Gram eigenvalue is well above nλ and suppresses the rest.</p>
          </div>
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title="The fit">
        <Plot
          height={props.compact ? 230 : 260}
          xDomain={[0, 1]}
          yDomain={[-2.2, 2.2]}
          xLabel="x"
          legend={[
            { label: 'data', color: C.orange, kind: 'dot' },
            { label: 'true curve', color: C.muted, dashed: true },
            { label: 'kernel ridge fit', color: C.aqua },
          ]}
        >
          {(s) => (
            <>
              <Line s={s} points={truth} color={C.muted} width={1.5} dashed />
              <Line s={s} points={curve} color={C.aqua} width={2.5} />
              <Dots s={s} points={data.xs.map((x, i) => [x, data.ys[i]] as [number, number])} color={C.orange} r={3.5} />
            </>
          )}
        </Plot>
        <div className="mt-1 text-xs text-muted">Thirty noisy samples of sin(2πx). The fit is a weighted sum of kernels centred on the data points.</div>
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Coefficients αᵢ">
          <Plot height={200} xDomain={[0, 1]} yDomain={[-1.15 * alphaMax, 1.15 * alphaMax]} xLabel="data point position" yFormat={compact}>
            {(s) => (
              <>
                <HLine s={s} y={0} />
                {data.xs.map((x, i) => (
                  <line key={i} x1={s.x(x)} x2={s.x(x)} y1={s.y(0)} y2={s.y(fit.alpha[i])} stroke={fit.alpha[i] >= 0 ? C.aqua : C.orange} strokeWidth={2} />
                ))}
                <Dots s={s} points={data.xs.map((x, i) => [x, fit.alpha[i]] as [number, number])} color={C.ink} r={2} ring={false} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">With a tiny λ and close data points, the weights become huge and alternate in sign: the fit is chasing noise.</div>
        </ChartCard>
        <ChartCard title="Gram matrix eigenvalues">
          <Plot
            height={200}
            xDomain={[0, KRR_N + 1]}
            yDomain={[SPECTRUM_FLOOR, 2]}
            xLabel="eigenvalue rank"
            xTickValues={[1, 10, 20, 30]}
            xFormat={(v) => fmt(v, 0)}
            yFormat={powerLabel}
            legend={[
              { label: 'fitted', color: C.aqua, kind: 'dot' },
              { label: 'suppressed', color: C.muted, kind: 'dot' },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={threshold} color={C.yellow} label="nλ" />
                <Dots s={s} points={dropped} color={C.muted} r={3} ring={false} />
                <Dots s={s} points={kept} color={C.aqua} r={3.5} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">Each direction is kept in proportion μᵢ/(μᵢ + nλ). Their sum is the effective degrees of freedom.</div>
        </ChartCard>
      </div>
      <Note>
        Thirty points at random positions in [0, 1], with y = sin(2πx) plus Gaussian noise of standard deviation {fmt(KRR_NOISE, 1)}. Kernel ridge regression solves α = (K + nλI)⁻¹y, computed here through the eigen-decomposition of the Gram matrix K. A very short ℓ makes each point’s influence vanish before the next point, so the fit falls back towards zero between them. A tiny λ lets the fit pass through the noise. The Gaussian kernel’s eigenvalues collapse within a few ranks, while the Laplace kernel’s decay slowly, which is why its fits can wiggle and kink. Test RMSE compares the fit with the true curve, so the best settings bring it well below the noise level.
      </Note>
    </LabFrame>
  );
}
