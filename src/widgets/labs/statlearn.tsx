import { useMemo, useState } from 'react';
import { Bars, C, Dots, Line, Plot, VLine, type Scales } from '@/components/charts';
import { Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { polyRow } from '@/lib/ml/models';
import { kaplanMeier, kmAt, kmMedian, kmSteps, logRank, naturalRoughness, naturalSplineRow, penalisedFit, truncatedPowerRow, type KMCurve } from '@/lib/ml/statlearn';
import { Random } from '@/lib/random';
import { linspace, quantile } from '@/lib/stats';
import { ChartCard, LabFrame, Note, RerollButton, str, type WidgetProps } from '../common';

/* ------------------------------ Splines ------------------------------ */

type SplineMethod = 'poly' | 'spline' | 'natural' | 'smooth';

const SPLINE_LABEL: Record<SplineMethod, string> = { poly: 'Polynomial', spline: 'Cubic spline', natural: 'Natural spline', smooth: 'Smoothing spline' };
const DF_MIN: Record<SplineMethod, number> = { poly: 1, spline: 4, natural: 2, smooth: 2 };
const DF_MAX = 16;
const SMOOTH_KNOTS = 20;
const SPLINE_VIEW: [number, number] = [-0.15, 1.15];
const SPLINE_Y: [number, number] = [-2, 2.6];

const splineTruth = (x: number) => 0.8 * Math.sin(2 * Math.PI * x) + 0.7 * Math.exp(-(((x - 0.3) / 0.07) ** 2));

let smoothOmega: number[][] | null = null;
const smoothKnots = linspace(0, 1, SMOOTH_KNOTS);

/** Lesson props: `method` (poly | spline | natural | smooth). */
export function SplinesLab(props: WidgetProps) {
  const [method, setMethod] = useState<SplineMethod>(() => {
    const m = str(props, 'method', 'spline');
    return m in SPLINE_LABEL ? (m as SplineMethod) : 'spline';
  });
  const [df, setDf] = useState(8);
  const [logLambda, setLogLambda] = useState(-4);
  const [n, setN] = useState(60);
  const [noise, setNoise] = useState(0.3);
  const [showTruth, setShowTruth] = useState(true);
  const [seed, reroll] = useSeed(21);
  const dfUsed = Math.max(DF_MIN[method], Math.min(DF_MAX, df));

  const data = useMemo(() => {
    const r = new Random(seed);
    const draw = (count: number) =>
      Array.from({ length: count }, () => {
        const x = r.next();
        return [x, splineTruth(x) + r.normal(0, noise)] as [number, number];
      });
    return { train: draw(n), test: draw(400) };
  }, [seed, n, noise]);

  const fit = useMemo(() => {
    // Knots at quantiles of x, so every piece gets a similar share of the data. A natural spline's outer knots sit at the ends of the data.
    const xs = data.train.map(([x]) => x).sort((a, b) => a - b);
    const knots =
      method === 'spline'
        ? Array.from({ length: dfUsed - 4 }, (_, i) => quantile(xs, (i + 1) / (dfUsed - 3), true))
        : method === 'natural'
          ? Array.from({ length: dfUsed }, (_, i) => quantile(xs, i / (dfUsed - 1), true))
          : method === 'smooth'
            ? smoothKnots
            : [];
    const row = (x: number): number[] => (method === 'poly' ? polyRow(x, dfUsed - 1) : method === 'spline' ? truncatedPowerRow(x, knots) : naturalSplineRow(x, knots));
    const X = data.train.map(([x]) => row(x));
    const y = data.train.map(([, v]) => v);
    // Rescale each column to a maximum of 1 so the solver stays well conditioned.
    const scale = X[0].map((_, j) => Math.max(1e-12, ...X.map((r) => Math.abs(r[j]))));
    const Xs = X.map((r) => r.map((v, j) => v / scale[j]));
    let omega: number[][] | null = null;
    if (method === 'smooth') {
      smoothOmega ??= naturalRoughness(smoothKnots);
      omega = smoothOmega.map((r, a) => r.map((v, b) => v / (scale[a] * scale[b])));
    }
    const { coef, df: edf } = penalisedFit(Xs, y, 10 ** logLambda, omega);
    const predict = (x: number) => row(x).reduce((s, v, j) => s + (v / scale[j]) * coef[j], 0);
    const rmse = (pts: [number, number][]) => Math.sqrt(pts.reduce((s, [x, v]) => s + (v - predict(x)) ** 2, 0) / pts.length);
    const clip = (v: number) => Math.max(-20, Math.min(20, v));
    // Pieces between knots, drawn in alternating colours.
    const breaks = method === 'spline' || method === 'natural' ? [SPLINE_VIEW[0], ...knots.filter((k) => k > SPLINE_VIEW[0] && k < SPLINE_VIEW[1]), SPLINE_VIEW[1]] : [SPLINE_VIEW[0], SPLINE_VIEW[1]];
    const pieces = breaks.slice(0, -1).map((b0, i) => linspace(b0, breaks[i + 1], Math.max(8, Math.ceil(240 * (breaks[i + 1] - b0)))).map((x) => [x, clip(predict(x))] as [number, number]));
    return { knots, pieces, edf, p: X[0].length, train: rmse(data.train), test: rmse(data.test) };
  }, [data, method, dfUsed, logLambda]);

  const truth = useMemo(() => linspace(SPLINE_VIEW[0], SPLINE_VIEW[1], 261).map((x) => [x, splineTruth(x)] as [number, number]), []);
  const dfSub = method === 'poly' ? `degree ${dfUsed - 1}` : method === 'spline' ? `${dfUsed - 4} interior knots` : method === 'natural' ? `${dfUsed} knots, 2 at the edges` : 'effective, set by λ';

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Degrees of freedom" value={method === 'smooth' ? fmt(fit.edf, 1) : String(fit.p)} sub={dfSub} />
          <Stat label="Training RMSE" value={fmt(fit.train, 3)} />
          <Stat label="Test RMSE" value={fmt(fit.test, 3)} tone="brand" sub="on 400 fresh points" />
          <Stat label="Noise σ" value={fmt(noise, 2)} sub="floor for test RMSE" />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Method</div>
            <Segmented size="sm" value={method} onChange={setMethod} options={(Object.keys(SPLINE_LABEL) as SplineMethod[]).map((m) => ({ value: m, label: SPLINE_LABEL[m] }))} />
          </div>
          {method === 'smooth' ? (
            <Slider label="Roughness penalty log₁₀ λ" value={logLambda} min={-8} max={1} step={0.1} onChange={setLogLambda} format={(v) => fmt(v, 1)} hint="Large λ punishes curvature; λ → ∞ leaves a straight line." />
          ) : (
            <Slider label="Degrees of freedom" value={dfUsed} min={DF_MIN[method]} max={DF_MAX} step={1} onChange={setDf} hint="The number of basis functions, and so of coefficients, the fit can use." />
          )}
          <Slider label="Training points" value={n} min={20} max={200} step={10} onChange={setN} />
          <Slider label="Noise σ" value={noise} min={0.05} max={0.6} step={0.05} onChange={setNoise} format={(v) => fmt(v, 2)} />
          <Toggle checked={showTruth} onChange={setShowTruth} label="Show the true curve" description="The function the data was generated from." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title={SPLINE_LABEL[method]}>
        <Plot
          height={props.compact ? 280 : 340}
          xDomain={SPLINE_VIEW}
          yDomain={SPLINE_Y}
          xLabel="x"
          yLabel="y"
          legend={[
            { label: 'training data', color: C.muted, kind: 'dot' },
            { label: 'fit (pieces alternate colour)', color: C.blue },
            ...(showTruth ? [{ label: 'true curve', color: C.green, dashed: true }] : []),
            { label: 'no data', color: 'var(--am-line-strong)', kind: 'box' as const },
          ]}
        >
          {(s) => (
            <>
              <Bars
                s={s}
                bars={[
                  { x0: SPLINE_VIEW[0], x1: 0, y: SPLINE_Y[1] },
                  { x0: 1, x1: SPLINE_VIEW[1], y: SPLINE_Y[1] },
                ]}
                base={SPLINE_Y[0]}
                color="var(--am-line-strong)"
                opacity={0.35}
                gap={0}
                radius={0}
              />
              {method !== 'smooth' && fit.knots.map((k) => <VLine key={k} s={s} x={k} width={1} />)}
              <Dots s={s} points={data.train} color={C.muted} r={2.6} ring={false} opacity={0.9} />
              {showTruth && <Line s={s} points={truth} color={C.green} width={1.6} dashed />}
              {fit.pieces.map((pts, i) => (
                <Line key={i} s={s} points={pts} color={i % 2 ? C.violet : C.blue} width={2.6} />
              ))}
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>
        The shaded strips have no training data. A high-degree polynomial swings wildly near the edges and beyond them, and so does a cubic spline past its last knot. A natural spline is forced to be a straight line out there. Each coloured piece is a cubic, joined to its neighbours with the same value, slope and curvature.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Survival ------------------------------ */

type CensorHandling = 'km' | 'drop' | 'event';

const CENSOR_LABEL: Record<CensorHandling, string> = { km: 'Kaplan–Meier', drop: 'Drop them', event: 'Count as churned' };
const SURV_MEDIAN_A = 12;
const SURV_VIEW = 48;

interface Group {
  times: number[];
  events: boolean[];
}

function curveFor(g: Group, handling: CensorHandling): KMCurve {
  if (handling === 'drop') {
    const kept = g.times.filter((_, i) => g.events[i]);
    return kaplanMeier(kept, kept.map(() => true));
  }
  return kaplanMeier(g.times, handling === 'event' ? g.times.map(() => true) : g.events);
}

/** Short vertical ticks on a survival curve, the usual mark for a censored subject. */
function CensorTicks({ s, points, color }: { s: Scales; points: [number, number][]; color: string }) {
  if (!points.length) return null;
  const d = points.map(([t, v]) => `M${s.x(t).toFixed(1)},${(s.y(v) - 5).toFixed(1)}v10`).join('');
  return <path d={d} stroke={color} strokeWidth={1.4} opacity={0.75} />;
}

const monthLabel = (m: number | null, end: number) => (m === null ? `> ${fmt(end, 0)} mo` : `${fmt(m, 1)} mo`);

/** Lesson props: `handling` (km | drop | event). */
export function SurvivalLab(props: WidgetProps) {
  const [n, setN] = useState(150);
  const [hr, setHr] = useState(0.6);
  const [shape, setShape] = useState(1);
  const [study, setStudy] = useState(24);
  const [dropout, setDropout] = useState(0.01);
  const [handling, setHandling] = useState<CensorHandling>(() => {
    const h = str(props, 'handling', 'km');
    return h in CENSOR_LABEL ? (h as CensorHandling) : 'km';
  });
  const [showTruth, setShowTruth] = useState(true);
  const [seed, reroll] = useSeed(13);

  const scaleA = SURV_MEDIAN_A / Math.log(2) ** (1 / shape);
  const scaleB = scaleA * hr ** (-1 / shape);
  const trueMedianB = SURV_MEDIAN_A * hr ** (-1 / shape);

  const groups = useMemo(() => {
    const r = new Random(seed);
    const make = (scale: number): Group => {
      const times: number[] = [];
      const events: boolean[] = [];
      for (let i = 0; i < n; i++) {
        const u = r.next();
        const joined = r.next();
        const v = r.next();
        const churn = scale * (-Math.log(1 - u)) ** (1 / shape);
        // Sign-ups are spread over the study, so each customer has been watched for a different length of time.
        const watched = study * joined;
        const leftForOtherReasons = dropout > 0 ? -Math.log(1 - v) / dropout : Infinity;
        const censorAt = Math.min(watched, leftForOtherReasons);
        times.push(Math.min(churn, censorAt));
        events.push(churn <= censorAt);
      }
      return { times, events };
    };
    return { a: make(scaleA), b: make(scaleB) };
  }, [seed, n, scaleA, scaleB, shape, study, dropout]);

  const result = useMemo(() => {
    const one = (g: Group) => {
      const km = curveFor(g, handling);
      const end = Math.max(...(handling === 'drop' ? km.times : g.times), 0);
      return { km, end, median: kmMedian(km), steps: kmSteps(km, end), ticks: handling === 'km' ? kaplanMeier(g.times, g.events).censored.map((t) => [t, kmAt(km, t)] as [number, number]) : [] };
    };
    const censored = [...groups.a.events, ...groups.b.events].filter((e) => !e).length / (2 * n);
    return { a: one(groups.a), b: one(groups.b), test: logRank(groups.a, groups.b), censored };
  }, [groups, handling, n]);

  const truth = (scale: number) => linspace(0, SURV_VIEW, 121).map((t) => [t, Math.exp(-((t / scale) ** shape))] as [number, number]);
  const p = result.test.p;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Median, current flow" value={monthLabel(result.a.median, result.a.end)} sub={`true: ${fmt(SURV_MEDIAN_A, 1)} mo`} />
          <Stat label="Median, new flow" value={monthLabel(result.b.median, result.b.end)} tone="brand" sub={`true: ${fmt(trueMedianB, 1)} mo`} />
          <Stat label="Censored" value={pct(result.censored, 0)} sub="outcome not seen yet" />
          <Stat label="Log-rank test" value={p < 0.001 ? 'p < 0.001' : `p = ${fmt(p, 3)}`} sub={`${result.test.observedA} vs ${fmt(result.test.expectedA, 0)} expected`} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Censored customers</div>
            <Segmented size="sm" value={handling} onChange={setHandling} options={(Object.keys(CENSOR_LABEL) as CensorHandling[]).map((h) => ({ value: h, label: CENSOR_LABEL[h] }))} />
          </div>
          <Slider label="Hazard ratio, new vs current" value={hr} min={0.3} max={2} step={0.05} onChange={setHr} format={(v) => `${fmt(v, 2)}×`} hint="Below 1, the new flow lowers the churn rate at every moment." />
          <Slider label="Hazard shape k" value={shape} min={0.5} max={3} step={0.1} onChange={setShape} format={(v) => (v < 0.95 ? `${fmt(v, 1)} · falling risk` : v > 1.05 ? `${fmt(v, 1)} · rising risk` : '1 · constant risk')} />
          <Slider label="Study length (months)" value={study} min={6} max={48} step={1} onChange={setStudy} />
          <Slider label="Other drop-outs per month" value={dropout} min={0} max={0.08} step={0.005} onChange={setDropout} format={(v) => pct(v, 1)} />
          <Slider label="Customers per flow" value={n} min={30} max={500} step={10} onChange={setN} />
          <Toggle checked={showTruth} onChange={setShowTruth} label="Show the true curves" description="The survival curves the data was simulated from." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New customers" />}
    >
      <ChartCard title="Share still subscribed">
        <Plot
          height={props.compact ? 280 : 330}
          xDomain={[0, SURV_VIEW]}
          yDomain={[0, 1.02]}
          xLabel="months since sign-up"
          yFormat={(v) => pct(v, 0)}
          legend={[
            { label: 'current flow', color: C.blue },
            { label: 'new flow', color: C.orange },
            ...(showTruth ? [{ label: 'true curves', color: C.muted, dashed: true }] : []),
          ]}
        >
          {(s) => (
            <>
              <VLine s={s} x={study} label="study ends" width={1} />
              {showTruth && <Line s={s} points={truth(scaleA)} color={C.blue} width={1.4} dashed opacity={0.6} />}
              {showTruth && <Line s={s} points={truth(scaleB)} color={C.orange} width={1.4} dashed opacity={0.6} />}
              <Line s={s} points={result.a.steps} color={C.blue} width={2.4} />
              <Line s={s} points={result.b.steps} color={C.orange} width={2.4} />
              <CensorTicks s={s} points={result.a.ticks} color={C.blue} />
              <CensorTicks s={s} points={result.b.ticks} color={C.orange} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>
        Customers sign up throughout the study, so recent sign-ups are censored early: all we know is that they haven't churned yet. The small ticks mark them. Kaplan–Meier keeps them in the risk set until they drop out of view. Dropping them, or counting them as churned, makes churn look faster than it really is.
      </Note>
    </LabFrame>
  );
}
