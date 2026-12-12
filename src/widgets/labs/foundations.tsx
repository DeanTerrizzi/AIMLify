import { useMemo, useState } from 'react';
import { Bars, C, Dots, HLine, Line, Plot, VLine } from '@/components/charts';
import { Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { Random } from '@/lib/random';
import { normCdf } from '@/lib/stats';
import { bool, ChartCard, LabFrame, Note, RerollButton, str, type WidgetProps } from '../common';

/* ------------------------------ Function explorer ------------------------------ */

type Family = 'line' | 'parabola' | 'exp' | 'log' | 'sigmoid';

interface FamilyDef {
  label: string;
  formula: string;
  x: [number, number];
  y: [number, number];
  x0: number;
}

const FAMILIES: Record<Family, FamilyDef> = {
  line: { label: 'Line', formula: 'f(x) = w·x + b', x: [-5, 5], y: [-10, 10], x0: 1 },
  parabola: { label: 'Parabola', formula: 'f(x) = a(x − h)² + k', x: [-5, 5], y: [-6, 12], x0: 2 },
  exp: { label: 'Exponential', formula: 'f(x) = c·e^(kx)', x: [-4, 4], y: [-1, 16], x0: 1 },
  log: { label: 'Logarithm', formula: 'f(x) = log_base(x)', x: [0, 10], y: [-4, 4], x0: 2 },
  sigmoid: { label: 'Sigmoid', formula: 'f(x) = 1 / (1 + e^−(wx + b))', x: [-6, 6], y: [-0.1, 1.1], x0: 0 },
};

const LOG_BASES = { '2': 2, e: Math.E, '10': 10 } as const;
type LogBase = keyof typeof LOG_BASES;

/** Lesson props: `family` (line | parabola | exp | log | sigmoid), `secant` (show the secant controls), `lock` (hide the family picker). */
export function FunctionPlotLab(props: WidgetProps) {
  const [family, setFamily] = useState<Family>(() => {
    const f = str(props, 'family', 'line');
    return f in FAMILIES ? (f as Family) : 'line';
  });
  const def = FAMILIES[family];
  const [w, setW] = useState(1.5);
  const [b, setB] = useState(1);
  const [a, setA] = useState(1);
  const [h, setH] = useState(0);
  const [k, setK] = useState(-2);
  const [c, setC] = useState(1);
  const [rate, setRate] = useState(0.6);
  const [base, setBase] = useState<LogBase>('2');
  const [x0, setX0] = useState(def.x0);
  const [tangent, setTangent] = useState(true);
  const [secant, setSecant] = useState(bool(props, 'secant', false));
  const [dx, setDx] = useState(1.5);

  const { f, df } = useMemo(() => {
    switch (family) {
      case 'line':
        return { f: (x: number) => w * x + b, df: () => w };
      case 'parabola':
        return { f: (x: number) => a * (x - h) ** 2 + k, df: (x: number) => 2 * a * (x - h) };
      case 'exp':
        return { f: (x: number) => c * Math.exp(rate * x), df: (x: number) => c * rate * Math.exp(rate * x) };
      case 'log': {
        const lb = Math.log(LOG_BASES[base]);
        return { f: (x: number) => Math.log(x) / lb, df: (x: number) => 1 / (x * lb) };
      }
      case 'sigmoid': {
        const sg = (x: number) => 1 / (1 + Math.exp(-(w * x + b)));
        return { f: sg, df: (x: number) => w * sg(x) * (1 - sg(x)) };
      }
    }
  }, [family, w, b, a, h, k, c, rate, base]);

  const xLo = family === 'log' ? 0.05 : def.x[0];
  const curve = useMemo(() => {
    const pts: [number, number][] = [];
    for (let i = 0; i <= 240; i++) {
      const x = xLo + ((def.x[1] - xLo) * i) / 240;
      const y = f(x);
      if (Number.isFinite(y)) pts.push([x, Math.max(-1e3, Math.min(1e3, y))]);
    }
    return pts;
  }, [f, def, xLo]);

  const px = Math.min(def.x[1], Math.max(xLo, x0));
  const y0 = f(px);
  const slope = df(px);
  const x1 = Math.min(def.x[1], Math.max(xLo, px + dx));
  const secSlope = x1 !== px ? (f(x1) - y0) / (x1 - px) : slope;
  const span = (x: number, m: number, y: number): [number, number][] => [
    [def.x[0], y + m * (def.x[0] - x)],
    [def.x[1], y + m * (def.x[1] - x)],
  ];

  const pick = (next: Family) => {
    setFamily(next);
    setX0(FAMILIES[next].x0);
  };

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label={`f(${fmt(px, 2)})`} value={fmt(y0, 3)} />
          <Stat label="Slope of the tangent" value={fmt(slope, 3)} tone="brand" sub={slope > 1e-9 ? 'uphill to the right' : slope < -1e-9 ? 'downhill to the right' : 'flat'} />
          {secant && <Stat label="Slope of the secant" value={fmt(secSlope, 3)} sub={`over a step of ${fmt(x1 - px, 2)}`} />}
          {secant && <Stat label="Gap to the tangent" value={fmt(Math.abs(secSlope - slope), 3)} sub="shrinks as the step shrinks" />}
        </>
      }
      controls={
        <>
          {!bool(props, 'lock', false) && (
            <div>
              <div className="mb-1.5 text-sm font-medium text-ink-soft">Function</div>
              <Segmented size="sm" value={family} onChange={pick} options={(Object.keys(FAMILIES) as Family[]).map((id) => ({ value: id, label: FAMILIES[id].label }))} />
            </div>
          )}
          <div className="rounded-xl bg-surface-2 px-3 py-2 font-mono text-sm text-ink">{def.formula}</div>
          {(family === 'line' || family === 'sigmoid') && (
            <>
              <Slider label="w (weight, the slope)" value={w} min={-3} max={3} step={0.1} onChange={setW} format={(v) => fmt(v, 1)} />
              <Slider label="b (bias, the shift)" value={b} min={-5} max={5} step={0.1} onChange={setB} format={(v) => fmt(v, 1)} />
            </>
          )}
          {family === 'parabola' && (
            <>
              <Slider label="a (how wide, and which way up)" value={a} min={-2} max={2} step={0.1} onChange={setA} format={(v) => fmt(v, 1)} />
              <Slider label="h (left or right)" value={h} min={-3} max={3} step={0.1} onChange={setH} format={(v) => fmt(v, 1)} />
              <Slider label="k (up or down)" value={k} min={-5} max={5} step={0.1} onChange={setK} format={(v) => fmt(v, 1)} />
            </>
          )}
          {family === 'exp' && (
            <>
              <Slider label="c (starting value)" value={c} min={0.2} max={3} step={0.1} onChange={setC} format={(v) => fmt(v, 1)} />
              <Slider label="k (growth rate)" value={rate} min={-1.5} max={1.5} step={0.05} onChange={setRate} format={(v) => fmt(v, 2)} />
            </>
          )}
          {family === 'log' && (
            <div>
              <div className="mb-1.5 text-sm font-medium text-ink-soft">Base</div>
              <Segmented size="sm" value={base} onChange={setBase} options={(Object.keys(LOG_BASES) as LogBase[]).map((bk) => ({ value: bk, label: bk }))} />
            </div>
          )}
          <Slider label="Point x" value={px} min={xLo} max={def.x[1]} step={0.05} onChange={setX0} format={(v) => fmt(v, 2)} />
          <Toggle checked={tangent} onChange={setTangent} label="Show the tangent" description="The straight line that just touches the curve at x." />
          <Toggle checked={secant} onChange={setSecant} label="Show a secant" description="The line through x and a second point. Shrink the step to watch it become the tangent." />
          {secant && <Slider label="Step to the second point" value={dx} min={-3} max={3} step={0.05} onChange={(v) => setDx(Math.abs(v) < 0.01 ? 0.01 : v)} format={(v) => fmt(v, 2)} />}
        </>
      }
    >
      <ChartCard title={FAMILIES[family].label}>
        <Plot
          height={props.compact ? 260 : 320}
          xDomain={def.x}
          yDomain={def.y}
          xLabel="x"
          yLabel="f(x)"
          legend={[
            { label: 'f(x)', color: C.blue },
            ...(tangent ? [{ label: 'tangent', color: C.orange, dashed: true }] : []),
            ...(secant ? [{ label: 'secant', color: C.green }] : []),
          ]}
        >
          {(s) => (
            <>
              <HLine s={s} y={0} color="var(--am-line-strong)" dashed={false} width={1} />
              <VLine s={s} x={0} color="var(--am-line-strong)" dashed={false} width={1} />
              <Line s={s} points={curve} color={C.blue} width={2.5} />
              {tangent && <Line s={s} points={span(px, slope, y0)} color={C.orange} width={2} dashed />}
              {secant && <Line s={s} points={span(px, secSlope, y0)} color={C.green} width={2} />}
              {secant && <Dots s={s} points={[[x1, f(x1)]]} color={C.green} r={5} />}
              <Dots s={s} points={[[px, y0]]} color={C.orange} r={6} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>
        The tangent's slope is the function's rate of change at that point: how much f(x) changes per unit step in x, if you zoom in far enough. Gradient descent uses exactly this number to decide which way, and how far, to step.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ 2-D Gaussian ------------------------------ */

export function Gaussian2DLab(props: WidgetProps) {
  const [sx, setSx] = useState(1.2);
  const [sy, setSy] = useState(1);
  const [rho, setRho] = useState(0.7);
  const [slice, setSlice] = useState(1.5);
  const [showCond, setShowCond] = useState(true);
  const [seed, reroll] = useSeed(7);

  const z = useMemo(() => {
    const r = new Random(seed);
    return Array.from({ length: 500 }, () => [r.normal(), r.normal()] as const);
  }, [seed]);

  const lower = Math.sqrt(Math.max(0, 1 - rho * rho));
  const pts = z.map(([a, b]) => [sx * a, sy * (rho * a + lower * b)] as const);
  const ellipse = (rad: number) =>
    Array.from({ length: 121 }, (_, i) => {
      const t = (2 * Math.PI * i) / 120;
      const u = Math.cos(t);
      const v = Math.sin(t);
      return [rad * sx * u, rad * sy * (rho * u + lower * v)] as [number, number];
    });
  const condMean = rho * (sy / sx) * slice;
  const condSd = sy * lower;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Correlation ρ" value={fmt(rho, 2)} />
          <Stat label="Covariance" value={fmt(rho * sx * sy, 2)} />
          <Stat label={`E[y | x = ${fmt(slice, 1)}]`} value={fmt(condMean, 2)} tone="brand" />
          <Stat label="SD of y given x" value={fmt(condSd, 2)} sub={`was ${fmt(sy, 2)} before seeing x`} />
        </>
      }
      controls={
        <>
          <Slider label="σx (spread of x)" value={sx} min={0.4} max={2} step={0.05} onChange={setSx} format={(v) => fmt(v, 2)} />
          <Slider label="σy (spread of y)" value={sy} min={0.4} max={2} step={0.05} onChange={setSy} format={(v) => fmt(v, 2)} />
          <Slider label="Correlation ρ" value={rho} min={-0.95} max={0.95} step={0.05} onChange={setRho} format={(v) => fmt(v, 2)} />
          <Toggle checked={showCond} onChange={setShowCond} label="Condition on x" description="Fix x and see the distribution of y that remains." />
          {showCond && <Slider label="Observed x" value={slice} min={-3} max={3} step={0.1} onChange={setSlice} format={(v) => fmt(v, 1)} />}
        </>
      }
      actions={<RerollButton onClick={reroll} label="New samples" />}
    >
      <ChartCard title="Samples, with 1σ and 2σ ellipses">
        <Plot
          height={props.compact ? 280 : 340}
          xDomain={[-4, 4]}
          yDomain={[-4, 4]}
          xLabel="x"
          yLabel="y"
          legend={[
            { label: 'samples', color: C.blue, kind: 'dot' },
            { label: 'equal-density ellipses', color: C.violet },
            ...(showCond ? [{ label: 'E[y | x], the regression line', color: C.orange, dashed: true }] : []),
          ]}
        >
          {(s) => (
            <>
              <Dots s={s} points={pts} color={C.blue} r={2.2} ring={false} opacity={0.45} />
              <Line s={s} points={ellipse(1)} color={C.violet} width={2} />
              <Line s={s} points={ellipse(2)} color={C.violet} width={1.5} dashed />
              {showCond && (
                <>
                  <Line s={s} points={[[-4, rho * (sy / sx) * -4], [4, rho * (sy / sx) * 4]]} color={C.orange} width={1.5} dashed />
                  <VLine s={s} x={slice} color={C.green} dashed={false} width={1} />
                  <Line s={s} points={[[slice, condMean - 2 * condSd], [slice, condMean + 2 * condSd]]} color={C.green} width={6} opacity={0.5} />
                  <Dots s={s} points={[[slice, condMean]]} color={C.orange} r={6} />
                </>
              )}
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>
        The green bar spans the conditional mean ± 2 standard deviations of y once x is known. Its centre slides along the regression line, with slope ρσy/σx. Its length, σy√(1 − ρ²), doesn't depend on which x you observed: it only shrinks as |ρ| grows.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Monte Carlo π ------------------------------ */

const MC_SIGMA = 4 * Math.sqrt((Math.PI / 4) * (1 - Math.PI / 4));

export function MonteCarloLab(props: WidgetProps) {
  const [exp10, setExp10] = useState(3);
  const [seed, reroll] = useSeed(11);
  const n = Math.round(10 ** exp10);

  const sim = useMemo(() => {
    const r = new Random(seed);
    const darts: [number, number, boolean][] = [];
    const path: [number, number][] = [];
    let inside = 0;
    let nextMark = 10;
    for (let i = 1; i <= n; i++) {
      const x = r.next();
      const y = r.next();
      const hit = x * x + y * y <= 1;
      if (hit) inside++;
      if (i <= 1500) darts.push([x, y, hit]);
      if (i >= nextMark || i === n) {
        path.push([Math.log10(i), (4 * inside) / i]);
        nextMark = Math.ceil(i * 1.08);
      }
    }
    return { estimate: (4 * inside) / n, darts, path };
  }, [n, seed]);

  const se = MC_SIGMA / Math.sqrt(n);
  const arc = Array.from({ length: 61 }, (_, i) => {
    const t = (Math.PI / 2) * (i / 60);
    return [Math.cos(t), Math.sin(t)] as [number, number];
  });
  const band = Array.from({ length: 41 }, (_, i) => 1 + (i / 40) * (Math.max(exp10, 1.01) - 1));

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Darts thrown" value={n.toLocaleString()} />
          <Stat label="Estimate of π" value={fmt(sim.estimate, 4)} tone="brand" />
          <Stat label="Actual error" value={fmt(Math.abs(sim.estimate - Math.PI), 4)} />
          <Stat label="Expected error (1 s.d.)" value={fmt(se, 4)} sub="≈ 1.64 / √n" />
        </>
      }
      controls={
        <>
          <Slider label="Number of darts" value={exp10} min={1} max={5} step={0.25} onChange={setExp10} format={() => n.toLocaleString()} />
          <Note>Each dart lands at a random point in the unit square. The fraction inside the quarter circle estimates its area, π/4. Multiply by 4 and you have π.</Note>
        </>
      }
      actions={<RerollButton onClick={reroll} label="Throw again" />}
    >
      <div className="grid gap-4 md:grid-cols-[minmax(0,0.8fr)_minmax(0,1.2fr)]">
        <ChartCard title={n > 1500 ? 'The first 1,500 darts' : 'Darts'}>
          <Plot height={props.compact ? 240 : 280} xDomain={[0, 1]} yDomain={[0, 1]} xTicks={3} yTicks={3}>
            {(s) => (
              <>
                <Dots s={s} points={sim.darts.filter((d) => d[2]).map((d) => [d[0], d[1]] as const)} color={C.blue} r={2} ring={false} opacity={0.7} />
                <Dots s={s} points={sim.darts.filter((d) => !d[2]).map((d) => [d[0], d[1]] as const)} color={C.orange} r={2} ring={false} opacity={0.7} />
                <Line s={s} points={arc} color="var(--am-ink)" width={1.5} />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title="Running estimate">
          <Plot
            height={props.compact ? 240 : 280}
            xDomain={[1, Math.max(exp10, 1.5)]}
            yDomain={[2.4, 3.9]}
            xLabel="darts"
            xFormat={(v) => (10 ** v >= 1000 ? `${Math.round(10 ** v / 1000)}k` : String(Math.round(10 ** v)))}
            legend={[
              { label: 'estimate', color: C.blue },
              { label: 'π ± 2 s.d.', color: C.orange, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={Math.PI} color={C.orange} label="π" />
                <Line s={s} points={band.map((v) => [v, Math.PI + (2 * MC_SIGMA) / Math.sqrt(10 ** v)] as [number, number])} color={C.orange} width={1.2} dashed />
                <Line s={s} points={band.map((v) => [v, Math.PI - (2 * MC_SIGMA) / Math.sqrt(10 ** v)] as [number, number])} color={C.orange} width={1.2} dashed />
                <Line s={s} points={sim.path} color={C.blue} width={2} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>The funnel narrows like 1/√n: each tenfold increase in darts shrinks the typical error by about a factor of three, not ten.</Note>
    </LabFrame>
  );
}

/* ------------------------------ Multiple testing ------------------------------ */

type Method = 'none' | 'bonferroni' | 'bh';
const METHOD_LABEL: Record<Method, string> = { none: 'No correction', bonferroni: 'Bonferroni', bh: 'Benjamini–Hochberg' };

export function MultipleTestingLab(props: WidgetProps) {
  const [m, setM] = useState(200);
  const [frac, setFrac] = useState(0.1);
  const [effect, setEffect] = useState(3);
  const [alpha, setAlpha] = useState(0.05);
  const [seed, reroll] = useSeed(3);

  const tests = useMemo(() => {
    const r = new Random(seed);
    const real = Math.round(frac * m);
    return Array.from({ length: m }, (_, i) => {
      const isReal = i < real;
      const zv = r.normal(isReal ? effect : 0, 1);
      return { real: isReal, p: 2 * (1 - normCdf(Math.abs(zv))) };
    });
  }, [m, frac, effect, seed]);

  const results = useMemo(() => {
    const sorted = [...tests].sort((x, y) => x.p - y.p);
    let k = 0;
    sorted.forEach((t, i) => {
      if (t.p <= ((i + 1) * alpha) / m) k = i + 1;
    });
    const bhCut = k ? sorted[k - 1].p : -1;
    const rule: Record<Method, (p: number) => boolean> = {
      none: (p) => p <= alpha,
      bonferroni: (p) => p <= alpha / m,
      bh: (p) => p <= bhCut,
    };
    const out = {} as Record<Method, { found: number; falseFound: number; missed: number }>;
    for (const method of Object.keys(rule) as Method[]) {
      const found = tests.filter((t) => rule[method](t.p));
      out[method] = { found: found.length, falseFound: found.filter((t) => !t.real).length, missed: tests.filter((t) => t.real && !rule[method](t.p)).length };
    }
    return { out, sorted };
  }, [tests, alpha, m]);

  const show = Math.min(m, Math.max(30, 2 * results.out.bh.found + 10));
  const shown = results.sorted.slice(0, show);
  const yMax = Math.max(alpha * 1.4, shown[shown.length - 1]?.p ?? alpha);
  const nullCount = tests.filter((t) => !t.real).length;
  const bins = useMemo(() => {
    const edges = Array.from({ length: 21 }, (_, i) => i / 20);
    return edges.slice(0, -1).map((x0, i) => ({
      x0,
      x1: edges[i + 1],
      nulls: tests.filter((t) => !t.real && t.p >= x0 && (t.p < edges[i + 1] || (i === 19 && t.p <= 1))).length,
      reals: tests.filter((t) => t.real && t.p >= x0 && (t.p < edges[i + 1] || (i === 19 && t.p <= 1))).length,
    }));
  }, [tests]);
  const histMax = Math.max(1, ...bins.map((b) => b.nulls + b.reals)) * 1.1;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          {(Object.keys(METHOD_LABEL) as Method[]).map((method) => {
            const r = results.out[method];
            return (
              <Stat
                key={method}
                label={METHOD_LABEL[method]}
                value={`${r.found} found`}
                tone={method === 'bh' ? 'brand' : undefined}
                sub={`${r.falseFound} false · ${r.missed} missed${r.found ? ` · ${pct(r.falseFound / r.found, 0)} false` : ''}`}
              />
            );
          })}
          <Stat label="Real effects" value={String(m - nullCount)} sub={`${nullCount} tests with no effect`} />
        </>
      }
      controls={
        <>
          <Slider label="Number of tests" value={m} min={10} max={1000} step={10} onChange={setM} />
          <Slider label="Share with a real effect" value={frac} min={0} max={0.5} step={0.01} onChange={setFrac} format={(v) => pct(v, 0)} />
          <Slider label="Effect size (in standard errors)" value={effect} min={0} max={5} step={0.1} onChange={setEffect} format={(v) => fmt(v, 1)} />
          <Slider label="α (and the BH level q)" value={alpha} min={0.01} max={0.2} step={0.01} onChange={setAlpha} format={(v) => fmt(v, 2)} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="Rerun the tests" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Histogram of p-values">
          <Plot
            height={props.compact ? 220 : 260}
            xDomain={[0, 1]}
            yDomain={[0, histMax]}
            xLabel="p-value"
            legend={[
              { label: 'no real effect', color: C.orange, kind: 'box' },
              { label: 'real effect', color: C.blue, kind: 'box' },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={bins.map((b) => ({ x0: b.x0, x1: b.x1, y: b.nulls + b.reals }))} color={C.orange} radius={2} />
                <Bars s={s} bars={bins.map((b) => ({ x0: b.x0, x1: b.x1, y: b.reals }))} color={C.blue} radius={2} />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title={`The ${show} smallest p-values, sorted`}>
          <Plot
            height={props.compact ? 220 : 260}
            xDomain={[0, show + 1]}
            yDomain={[0, yMax]}
            xLabel="rank"
            yFormat={(v) => fmt(v, 3)}
            legend={[
              { label: 'BH line k·q/m', color: C.green },
              { label: 'Bonferroni α/m', color: C.violet, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={alpha} label="α" />
                <HLine s={s} y={alpha / m} color={C.violet} />
                <Line s={s} points={[[0, 0], [show + 1, ((show + 1) * alpha) / m]]} color={C.green} width={2} />
                <Dots s={s} points={shown.map((t, i) => [i + 1, t.p] as const).filter((_, i) => !shown[i].real)} color={C.orange} r={3} />
                <Dots s={s} points={shown.map((t, i) => [i + 1, t.p] as const).filter((_, i) => shown[i].real)} color={C.blue} r={3} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        Tests with no real effect give p-values spread evenly between 0 and 1, so about α of them pass any fixed threshold by luck. Benjamini–Hochberg rejects every p-value up to the last one under the green line; Bonferroni only those under the tiny α/m line.
      </Note>
    </LabFrame>
  );
}
