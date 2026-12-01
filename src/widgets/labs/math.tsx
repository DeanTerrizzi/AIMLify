import { useMemo, useState } from 'react';
import { C, Dots, HLine, Line, Plot, VLine } from '@/components/charts';
import { Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { eig2 } from '@/lib/ml/models';
import { optimize, SURFACES, type SurfaceId } from '@/lib/ml/neural';
import { Random } from '@/lib/random';
import { normCdf } from '@/lib/stats';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';
import { Arrow, FieldMap } from './viz';

/* ---------------------------- Gradient descent ---------------------------- */

const GD_SURFACES: SurfaceId[] = ['bowl', 'valley', 'saddle', 'bumpy', 'rosenbrock'];

/** Log-scaled field in [0, 1] for shading a loss surface. */
function surfaceShade(id: SurfaceId) {
  const sf = SURFACES[id];
  const vals: number[] = [];
  for (let i = 0; i <= 30; i++)
    for (let j = 0; j <= 30; j++) vals.push(sf.f(sf.xDomain[0] + ((sf.xDomain[1] - sf.xDomain[0]) * i) / 30, sf.yDomain[0] + ((sf.yDomain[1] - sf.yDomain[0]) * j) / 30));
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  return (x: number, y: number) => Math.log1p(sf.f(x, y) - lo) / Math.log1p(hi - lo);
}

export function GradientDescentLab(props: WidgetProps) {
  const [surface, setSurface] = useState<SurfaceId>(str(props, 'surface', 'bowl'));
  const [lr, setLr] = useState(num(props, 'lr', 0.1));
  const [steps, setSteps] = useState(num(props, 'steps', 40));
  const sf = SURFACES[surface];
  const [start, setStart] = useState<[number, number] | null>(null);
  const from = start ?? sf.start;
  const shade = useMemo(() => surfaceShade(surface), [surface]);
  const path = useMemo(() => optimize(sf, from, 'sgd', lr, steps), [sf, from, lr, steps]);
  const losses = path.map(([x, y]) => sf.f(x, y));
  const diverged = path.length < steps + 1;
  const end = path[path.length - 1];
  const minima: [number, number][] = surface === 'saddle' ? [sf.minimum, [0, -Math.SQRT2]] : [sf.minimum];
  const dist = Math.min(...minima.map((m) => Math.hypot(end[0] - m[0], end[1] - m[1])));
  const prev = path[Math.max(0, path.length - 2)];
  const moving = Math.hypot(end[0] - prev[0], end[1] - prev[1]) > 1e-4;
  const status = diverged ? 'Diverged' : dist < 0.01 ? 'Converged' : moving ? 'Still descending' : 'Stuck in a local minimum';
  const clip = (v: number, d: [number, number]) => Math.max(d[0] - 1, Math.min(d[1] + 1, v));

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Status" value={status} tone={diverged ? 'bad' : dist < 0.01 ? 'good' : 'brand'} />
          <Stat label="Loss at start" value={fmt(losses[0], 3)} />
          <Stat label="Loss now" value={Number.isFinite(losses[losses.length - 1]) ? fmt(losses[losses.length - 1], 4) : '∞'} />
          <Stat label="Steps taken" value={path.length - 1} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Loss surface</div>
            <Segmented
              size="sm"
              value={surface}
              onChange={(v) => {
                setSurface(v);
                setStart(null);
              }}
              options={GD_SURFACES.map((id) => ({ value: id, label: SURFACES[id].label }))}
            />
          </div>
          <Slider label="Learning rate η" value={lr} min={0.005} max={1.2} step={0.005} onChange={setLr} format={(v) => fmt(v, 3)} hint="Each step moves by −η × gradient." />
          <Slider label="Steps" value={steps} min={1} max={300} onChange={setSteps} />
        </>
      }
      actions={<RerollButton onClick={() => setStart(null)} label="Reset start point" />}
    >
      <ChartCard title="The loss surface, seen from above (tap to choose a start point)">
        <Plot height={props.compact ? 260 : 320} xDomain={sf.xDomain} yDomain={sf.yDomain} onClickData={(x, y) => setStart([x, y])} legend={[{ label: 'Gradient-descent path', color: C.orange }, { label: 'Minimum', color: C.green, kind: 'dot' }]}>
          {(s) => (
            <>
              <FieldMap s={s} value={shade} />
              <Line s={s} points={path.map(([x, y]) => [clip(x, sf.xDomain), clip(y, sf.yDomain)] as [number, number])} color={C.orange} width={2.2} />
              <Dots s={s} points={path.slice(0, 60).map(([x, y]) => [clip(x, sf.xDomain), clip(y, sf.yDomain)] as [number, number])} color={C.orange} r={2.6} />
              <Dots s={s} points={[sf.minimum]} color={C.green} r={5} />
              <Dots s={s} points={[from]} color="var(--am-ink)" r={4.5} />
            </>
          )}
        </Plot>
      </ChartCard>
      <ChartCard title="Loss after each step">
        <Plot
          height={150}
          xDomain={[0, Math.max(1, path.length - 1)]}
          yDomain={[Math.min(0, ...losses.filter(Number.isFinite)), Math.max(...losses.filter(Number.isFinite)) * 1.05 || 1]}
          xLabel="Step"
          crosshair={(x) => {
            const i = Math.max(0, Math.min(losses.length - 1, Math.round(x)));
            return { x: i, rows: [{ label: 'loss', value: fmt(losses[i], 4), color: C.orange }] };
          }}
        >
          {(s) => <Line s={s} xs={losses.map((_, i) => i)} ys={losses} color={C.orange} />}
        </Plot>
      </ChartCard>
      <Note>Too small a learning rate crawls; too large overshoots and diverges. On the narrow valley, a rate that suits the steep direction is painfully slow along the shallow one, which is the problem momentum and Adam fix.</Note>
    </LabFrame>
  );
}

/* ------------------------- Matrices as transformations ----------------------- */

const MATRIX_PRESETS: Record<string, [number, number, number, number]> = {
  Identity: [1, 0, 0, 1],
  'Stretch x': [2, 0, 0, 1],
  'Rotate 45°': [Math.SQRT1_2, -Math.SQRT1_2, Math.SQRT1_2, Math.SQRT1_2],
  Shear: [1, 1, 0, 1],
  Reflect: [1, 0, 0, -1],
  Collapse: [1, 2, 0.5, 1],
};

export function MatrixLab(props: WidgetProps) {
  const [m, setM] = useState<[number, number, number, number]>([1.5, 0.5, 0.25, 1]);
  const [a, b, c, d] = m;
  const set = (i: number) => (v: number) => setM((old) => old.map((x, j) => (j === i ? v : x)) as [number, number, number, number]);
  const det = a * d - b * c;
  const e = eig2(a, b, c, d);
  const T = (x: number, y: number) => [a * x + b * y, c * x + d * y] as [number, number];
  const circle = Array.from({ length: 121 }, (_, i) => {
    const t = (i / 120) * 2 * Math.PI;
    return T(Math.cos(t), Math.sin(t));
  });
  const square: [number, number][] = [T(0, 0), T(1, 0), T(1, 1), T(0, 1), T(0, 0)];
  const lim = 3.2;
  const grid: [number, number][][] = [];
  for (let k = -3; k <= 3; k++) {
    grid.push([T(k, -3), T(k, 3)]);
    grid.push([T(-3, k), T(3, k)]);
  }

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Determinant (area scale)" value={fmt(det, 2)} tone={Math.abs(det) < 0.02 ? 'bad' : 'brand'} sub={det < 0 ? 'flips orientation' : undefined} />
          <Stat label="Eigenvalues" value={e.real ? `${fmt(e.values[0], 2)}, ${fmt(e.values[1], 2)}` : `${fmt(e.values[0], 2)} ± ${fmt(e.values[1], 2)}i`} />
          <Stat label="Rank" value={Math.abs(det) < 0.02 ? 1 : 2} />
          <Stat label="Real eigenvectors" value={e.real ? 'yes' : 'none (rotation)'} />
        </>
      }
      controls={
        <>
          <div className="grid grid-cols-2 gap-x-4 gap-y-3">
            <Slider label="a (top left)" value={a} min={-2} max={2} step={0.05} onChange={set(0)} format={(v) => fmt(v, 2)} />
            <Slider label="b (top right)" value={b} min={-2} max={2} step={0.05} onChange={set(1)} format={(v) => fmt(v, 2)} />
            <Slider label="c (bottom left)" value={c} min={-2} max={2} step={0.05} onChange={set(2)} format={(v) => fmt(v, 2)} />
            <Slider label="d (bottom right)" value={d} min={-2} max={2} step={0.05} onChange={set(3)} format={(v) => fmt(v, 2)} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Presets</div>
            <div className="flex flex-wrap gap-1.5">
              {Object.entries(MATRIX_PRESETS).map(([name, v]) => (
                <button key={name} type="button" onClick={() => setM(v)} className="rounded-lg border border-line px-2.5 py-1 text-xs font-semibold text-ink-soft hover:border-brand hover:text-ink">
                  {name}
                </button>
              ))}
            </div>
          </div>
        </>
      }
    >
      <ChartCard title={`A = [[${fmt(a, 2)}, ${fmt(b, 2)}], [${fmt(c, 2)}, ${fmt(d, 2)}]] applied to the plane`}>
        <Plot
          height={props.compact ? 300 : 360}
          xDomain={[-lim, lim]}
          yDomain={[-lim, lim]}
          legend={[
            { label: 'A·e₁ (first column)', color: C.orange },
            { label: 'A·e₂ (second column)', color: C.blue },
            { label: 'Unit circle after A', color: C.violet },
            ...(e.real ? [{ label: 'Eigenvector directions', color: C.green, dashed: true }] : []),
          ]}
        >
          {(s) => (
            <>
              {grid.map((g, i) => (
                <Line key={i} s={s} points={g} color="var(--am-line-strong)" width={1} />
              ))}
              <Line s={s} points={square} color={C.aqua} width={1.5} />
              <Line s={s} points={circle} color={C.violet} width={2} />
              {e.real &&
                e.vectors.map((v, i) => <Line key={i} s={s} points={[[-v[0] * 4, -v[1] * 4], [v[0] * 4, v[1] * 4]]} color={C.green} dashed width={1.5} />)}
              <Arrow s={s} from={[0, 0]} to={[a, c]} color={C.orange} width={2.5} />
              <Arrow s={s} from={[0, 0]} to={[b, d]} color={C.blue} width={2.5} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>The columns of A are where the basis vectors land, so every matrix is a recipe for moving the grid. The determinant is how much areas grow (the square's area), and eigenvectors are directions that only stretch. When the determinant hits 0 the plane collapses onto a line: information is lost and A has no inverse.</Note>
    </LabFrame>
  );
}

/* ------------------------- Entropy & cross-entropy -------------------------- */

const CLASSES = ['cat', 'dog', 'bird', 'fish'];

function normalise(v: number[]) {
  const s = v.reduce((a, b) => a + b, 0) || 1;
  return v.map((x) => x / s);
}

export function EntropyLab(props: WidgetProps) {
  const [p, setP] = useState([1, 0, 0, 0]);
  const [q, setQ] = useState([4, 2, 1, 1]);
  const [bits, setBits] = useState(false);
  const P = normalise(p);
  const Q = normalise(q);
  const log = (x: number) => (bits ? Math.log2(x) : Math.log(x));
  const H = -P.reduce((s, pi) => s + (pi > 0 ? pi * log(pi) : 0), 0);
  const CE = -P.reduce((s, pi, i) => s + (pi > 0 ? pi * log(Math.max(Q[i], 1e-12)) : 0), 0);
  const KL = CE - H;
  const unit = bits ? 'bits' : 'nats';
  const bar = (v: number, color: string) => <div className="h-3 rounded-full" style={{ width: `${Math.max(2, v * 100)}%`, background: color }} />;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label={`Entropy H(p), ${unit}`} value={fmt(H, 3)} />
          <Stat label={`Cross-entropy H(p, q)`} value={fmt(CE, 3)} tone="brand" />
          <Stat label={`KL(p ‖ q)`} value={fmt(KL, 3)} />
          <Stat label="Model's chance on the truth" value={pct(P.reduce((s, pi, i) => s + pi * Q[i], 0))} />
        </>
      }
      controls={
        <>
          <div className="text-sm font-semibold text-ink-soft">True distribution p</div>
          {CLASSES.map((c, i) => (
            <Slider key={`p${c}`} label={c} value={p[i]} min={0} max={4} step={0.1} onChange={(v) => setP(p.map((x, j) => (j === i ? v : x)))} format={() => pct(P[i], 0)} />
          ))}
          <div className="pt-2 text-sm font-semibold text-ink-soft">Model's prediction q</div>
          {CLASSES.map((c, i) => (
            <Slider key={`q${c}`} label={c} value={q[i]} min={0.01} max={4} step={0.01} onChange={(v) => setQ(q.map((x, j) => (j === i ? v : x)))} format={() => pct(Q[i], 0)} />
          ))}
          <Toggle checked={bits} onChange={setBits} label="Measure in bits" description="Log base 2 instead of the natural log." />
        </>
      }
    >
      <ChartCard title="p (truth) vs q (model)">
        <div className="space-y-3">
          {CLASSES.map((c, i) => (
            <div key={c} className="grid grid-cols-[52px_1fr] items-center gap-3 text-sm">
              <span className="font-semibold text-ink">{c}</span>
              <div className="space-y-1">
                {bar(P[i], 'var(--series-1)')}
                {bar(Q[i], 'var(--series-2)')}
              </div>
            </div>
          ))}
          <div className="flex gap-4 text-xs text-muted">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: 'var(--series-1)' }} /> truth p
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-sm" style={{ background: 'var(--series-2)' }} /> model q
            </span>
          </div>
        </div>
      </ChartCard>
      <Note>With a one-hot label (p all on one class), entropy is 0 and cross-entropy is just −log q(true class): the classification loss you minimise in training. Cross-entropy is always at least the entropy; the gap is the KL divergence, which is 0 only when q matches p exactly.</Note>
    </LabFrame>
  );
}

/* ------------------------------ A/B testing --------------------------------- */

/** Two-sided p-value of a two-proportion z-test. */
function pValue(c1: number, n1: number, c2: number, n2: number): number {
  if (!n1 || !n2) return 1;
  const p = (c1 + c2) / (n1 + n2);
  const se = Math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2));
  if (!se) return 1;
  const z = (c2 / n2 - c1 / n1) / se;
  return 2 * (1 - normCdf(Math.abs(z)));
}

function runExperiment(rng: Random, base: number, lift: number, perDay: number, days: number) {
  let c1 = 0;
  let c2 = 0;
  let n = 0;
  const ps: number[] = [];
  for (let d = 0; d < days; d++) {
    for (let i = 0; i < perDay; i++) {
      c1 += rng.next() < base ? 1 : 0;
      c2 += rng.next() < base * (1 + lift) ? 1 : 0;
    }
    n += perDay;
    ps.push(pValue(c1, n, c2, n));
  }
  return { ps, c1, c2, n };
}

export function ABTestLab(props: WidgetProps) {
  const [base, setBase] = useState(num(props, 'base', 0.05));
  const [lift, setLift] = useState(num(props, 'lift', 0.1));
  const [perDay, setPerDay] = useState(num(props, 'perDay', 400));
  const [days, setDays] = useState(num(props, 'days', 21));
  const [seed, reroll] = useSeed();

  const one = useMemo(() => runExperiment(new Random(seed), base, lift, perDay, days), [seed, base, lift, perDay, days]);
  const sims = useMemo(() => {
    const rng = new Random(seed + 1);
    let fpFinal = 0;
    let fpPeek = 0;
    let power = 0;
    const N = 200;
    for (let k = 0; k < N; k++) {
      const nul = runExperiment(rng, base, 0, perDay, days);
      if (nul.ps[nul.ps.length - 1] < 0.05) fpFinal++;
      if (nul.ps.some((p) => p < 0.05)) fpPeek++;
      const alt = runExperiment(rng, base, lift, perDay, days);
      if (alt.ps[alt.ps.length - 1] < 0.05) power++;
    }
    return { fpFinal: fpFinal / N, fpPeek: fpPeek / N, power: power / N };
  }, [seed, base, lift, perDay, days]);

  const observed = one.c1 ? one.c2 / one.c1 - 1 : 0;
  const logP = one.ps.map((p) => Math.log10(Math.max(p, 1e-6)));

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Final p-value" value={fmt(one.ps[one.ps.length - 1], 3)} tone={one.ps[one.ps.length - 1] < 0.05 ? 'good' : undefined} />
          <Stat label="Observed lift" value={pct(observed, 1)} sub={`true ${pct(lift, 0)}`} />
          <Stat label="Power (true lift detected)" value={pct(sims.power, 0)} />
          <Stat label="False positives with daily peeking" value={pct(sims.fpPeek, 0)} tone="bad" sub={`vs ${pct(sims.fpFinal, 0)} if you wait`} />
        </>
      }
      controls={
        <>
          <Slider label="Baseline conversion rate" value={base} min={0.01} max={0.3} step={0.005} onChange={setBase} format={(v) => pct(v, 1)} />
          <Slider label="True relative lift of B" value={lift} min={0} max={0.3} step={0.01} onChange={setLift} format={(v) => pct(v, 0)} />
          <Slider label="Users per arm per day" value={perDay} min={50} max={3000} step={50} onChange={setPerDay} />
          <Slider label="Days" value={days} min={3} max={42} onChange={setDays} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="Rerun experiment" />}
    >
      <ChartCard title="p-value after each day (log scale)">
        <Plot
          height={props.compact ? 220 : 260}
          xDomain={[1, days]}
          yDomain={[Math.min(-3, ...logP), 0]}
          xLabel="Day"
          yFormat={(v) => (v === 0 ? '1' : `1e${v}`)}
          crosshair={(x) => {
            const i = Math.max(0, Math.min(days - 1, Math.round(x) - 1));
            return { x: i + 1, title: `Day ${i + 1}`, rows: [{ label: 'p-value', value: fmt(one.ps[i], 4), color: C.blue }] };
          }}
        >
          {(s) => (
            <>
              <HLine s={s} y={Math.log10(0.05)} color={C.red} label="p = 0.05" />
              <Line s={s} xs={one.ps.map((_, i) => i + 1)} ys={logP} color={C.blue} />
              {one.ps.findIndex((p) => p < 0.05) >= 0 && <VLine s={s} x={one.ps.findIndex((p) => p < 0.05) + 1} color={C.orange} label="first dip" />}
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Set the true lift to 0%. The p-value still wanders below 0.05 now and then, so stopping the first time it dips (peeking) declares a fake winner far more than 5% of the time. Decide the sample size up front, or use a sequential test designed for peeking.</Note>
    </LabFrame>
  );
}
