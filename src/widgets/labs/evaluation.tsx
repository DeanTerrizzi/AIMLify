import { useMemo, useState } from 'react';
import { Bars, C, Dots, HLine, Line, Plot, VLine } from '@/components/charts';
import { Button, Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { confusionAt, ksStatistic, logLoss, metricsFrom, prCurve, psi, reliability, rocCurve } from '@/lib/ml/data';
import { sigmoid } from '@/lib/ml/models';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, type WidgetProps } from '../common';

function histogram(values: readonly number[], lo: number, hi: number, bins: number) {
  const h = new Array(bins).fill(0);
  for (const v of values) {
    const b = Math.floor(((v - lo) / (hi - lo)) * bins);
    if (b >= 0 && b < bins) h[b]++;
  }
  return h;
}

/* ------------------------- Thresholds, ROC and PR --------------------------- */

export function RocLab(props: WidgetProps) {
  const [sep, setSep] = useState(num(props, 'separation', 1.5));
  const [posRate, setPosRate] = useState(num(props, 'positiveRate', 0.2));
  const [threshold, setThreshold] = useState(0.5);
  const [seed, reroll] = useSeed();
  const data = useMemo(() => {
    const rng = new Random(seed);
    const n = 2000;
    const labels = Array.from({ length: n }, () => (rng.next() < posRate ? 1 : 0));
    const scores = labels.map((l) => sigmoid(rng.normal(l ? sep / 2 : -sep / 2, 1)));
    return { labels, scores, roc: rocCurve(scores, labels), pr: prCurve(scores, labels) };
  }, [sep, posRate, seed]);
  const c = confusionAt(data.scores, data.labels, threshold);
  const m = metricsFrom(c);
  const bins = 40;
  const pos = histogram(data.scores.filter((_, i) => data.labels[i] === 1), 0, 1, bins);
  const neg = histogram(data.scores.filter((_, i) => data.labels[i] === 0), 0, 1, bins);
  const hmax = Math.max(...pos, ...neg);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Precision" value={pct(m.precision, 1)} />
          <Stat label="Recall (TPR)" value={pct(m.recall, 1)} />
          <Stat label="False-positive rate" value={pct(m.fpr, 1)} />
          <Stat label="ROC AUC" value={fmt(data.roc.auc, 3)} tone="brand" sub={`PR AP ${fmt(data.pr.ap, 3)}`} />
        </>
      }
      controls={
        <>
          <Slider label="Threshold" value={threshold} min={0.01} max={0.99} step={0.01} onChange={setThreshold} format={(v) => fmt(v, 2)} hint="Predict positive when the score is at least this." />
          <Slider label="Class separation" value={sep} min={0} max={4} step={0.1} onChange={setSep} format={(v) => fmt(v, 1)} hint="How good the model is." />
          <Slider label="Share of positives" value={posRate} min={0.01} max={0.5} step={0.01} onChange={setPosRate} format={(v) => pct(v, 0)} />
          <div className="grid grid-cols-2 gap-2 text-center text-sm tabular">
            <div className="rounded-xl bg-emerald-500/10 p-2 text-good-ink">TP {c.tp}</div>
            <div className="rounded-xl bg-rose-500/10 p-2 text-bad-ink">FP {c.fp}</div>
            <div className="rounded-xl bg-rose-500/10 p-2 text-bad-ink">FN {c.fn}</div>
            <div className="rounded-xl bg-emerald-500/10 p-2 text-good-ink">TN {c.tn}</div>
          </div>
        </>
      }
      actions={<RerollButton onClick={reroll} label="New sample" />}
    >
      <ChartCard title="Model scores by true class">
        <Plot height={props.compact ? 170 : 190} xDomain={[0, 1]} yDomain={[0, hmax * 1.08]} xLabel="Score" legend={[{ label: 'Negatives', color: C.blue, kind: 'box' }, { label: 'Positives', color: C.orange, kind: 'box' }]}>
          {(s) => (
            <>
              <Bars s={s} bars={neg.map((v, i) => ({ x0: i / bins, x1: (i + 1) / bins, y: v }))} color={C.blue} opacity={0.55} gap={1} />
              <Bars s={s} bars={pos.map((v, i) => ({ x0: i / bins, x1: (i + 1) / bins, y: v }))} color={C.orange} opacity={0.6} gap={1} />
              <VLine s={s} x={threshold} color="var(--am-ink)" label="threshold" />
            </>
          )}
        </Plot>
      </ChartCard>
      <div className="grid gap-4 md:grid-cols-2">
        <ChartCard title="ROC curve">
          <Plot height={220} xDomain={[0, 1]} yDomain={[0, 1]} xLabel="False-positive rate" yLabel="True-positive rate">
            {(s) => (
              <>
                <Line s={s} points={[[0, 0], [1, 1]]} color="var(--am-faint)" dashed />
                <Line s={s} xs={data.roc.fpr} ys={data.roc.tpr} color={C.violet} />
                <Dots s={s} points={[[m.fpr, m.recall]]} color={C.red} r={5.5} />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title="Precision–recall curve">
          <Plot height={220} xDomain={[0, 1]} yDomain={[0, 1]} xLabel="Recall" yLabel="Precision">
            {(s) => (
              <>
                <HLine s={s} y={posRate} label="random" />
                <Line s={s} xs={data.pr.recall} ys={data.pr.precision} color={C.green} />
                <Dots s={s} points={[[m.recall, m.precision]]} color={C.red} r={5.5} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>The model outputs scores; the threshold turns them into decisions, trading false positives against false negatives. ROC AUC doesn't depend on the threshold or on class balance. Make positives rare and watch precision collapse while ROC barely changes, which is why precision–recall curves are the honest view for rare events like fraud.</Note>
    </LabFrame>
  );
}

/* --------------------------------- Leakage ---------------------------------- */

/** Nearest-centroid classifier accuracy with k-fold CV, selecting features inside or outside the folds. */
function cvAccuracy(X: number[][], y: number[], k: number, folds: number, leaky: boolean): number {
  const n = X.length;
  const p = X[0].length;
  const select = (rows: number[]) => {
    const ym = rows.reduce((s, i) => s + y[i], 0) / rows.length;
    const scores = Array.from({ length: p }, (_, j) => {
      const xm = rows.reduce((s, i) => s + X[i][j], 0) / rows.length;
      let cov = 0;
      let vx = 0;
      for (const i of rows) {
        cov += (X[i][j] - xm) * (y[i] - ym);
        vx += (X[i][j] - xm) ** 2;
      }
      return Math.abs(cov) / Math.sqrt(vx + 1e-12);
    });
    return scores
      .map((s, j) => [s, j] as const)
      .sort((a, b) => b[0] - a[0])
      .slice(0, k)
      .map(([, j]) => j);
  };
  const all = Array.from({ length: n }, (_, i) => i);
  const leakedFeatures = leaky ? select(all) : null;
  let correct = 0;
  for (let f = 0; f < folds; f++) {
    const test = all.filter((i) => i % folds === f);
    const train = all.filter((i) => i % folds !== f);
    const feats = leakedFeatures ?? select(train);
    const centroid = (cls: number) => feats.map((j) => {
      const rows = train.filter((i) => y[i] === cls);
      return rows.reduce((s, i) => s + X[i][j], 0) / Math.max(1, rows.length);
    });
    const c0 = centroid(0);
    const c1 = centroid(1);
    for (const i of test) {
      const d0 = feats.reduce((s, j, t) => s + (X[i][j] - c0[t]) ** 2, 0);
      const d1 = feats.reduce((s, j, t) => s + (X[i][j] - c1[t]) ** 2, 0);
      if ((d1 < d0 ? 1 : 0) === y[i]) correct++;
    }
  }
  return correct / n;
}

export function LeakageLab(props: WidgetProps) {
  const [features, setFeatures] = useState(num(props, 'features', 500));
  const [samples, setSamples] = useState(num(props, 'samples', 60));
  const [k, setK] = useState(20);
  const [signal, setSignal] = useState(false);
  const [seed, reroll] = useSeed();
  const res = useMemo(() => {
    const rng = new Random(seed);
    const make = (n: number) => {
      const y = Array.from({ length: n }, (_, i) => i % 2);
      const X = y.map((l) => Array.from({ length: features }, (_, j) => rng.normal(signal && j < 5 ? (l ? 0.5 : -0.5) : 0, 1)));
      return { X, y };
    };
    const d = make(samples);
    return { leaky: cvAccuracy(d.X, d.y, k, 5, true), honest: cvAccuracy(d.X, d.y, k, 5, false) };
  }, [features, samples, k, signal, seed]);
  const truth = signal ? 'above 50%' : '50% (coin flip)';
  const bars = [
    { label: 'Leaky CV (selected on all data)', v: res.leaky, color: C.red },
    { label: 'Honest CV (selected inside each fold)', v: res.honest, color: C.green },
  ];

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Leaky CV accuracy" value={pct(res.leaky, 0)} tone="bad" />
          <Stat label="Honest CV accuracy" value={pct(res.honest, 0)} tone="good" />
          <Stat label="True accuracy" value={truth} />
          <Stat label="Features per sample" value={fmt(features / samples, 1)} />
        </>
      }
      controls={
        <>
          <Slider label="Features" value={features} min={20} max={1000} step={10} onChange={setFeatures} />
          <Slider label="Samples" value={samples} min={20} max={300} step={10} onChange={setSamples} />
          <Slider label="Features kept by selection" value={k} min={1} max={50} onChange={setK} />
          <Toggle checked={signal} onChange={setSignal} label="Add a real signal" description="Five features genuinely predict the label." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title={signal ? 'Five real features hidden among noise' : 'The labels are pure coin flips: nothing can be learned'}>
        <div className="space-y-3">
          {bars.map((b) => (
            <div key={b.label}>
              <div className="mb-1 flex justify-between text-sm">
                <span className="text-ink-soft">{b.label}</span>
                <span className="font-semibold text-ink tabular">{pct(b.v, 1)}</span>
              </div>
              <div className="relative h-5 rounded-full bg-surface-2">
                <div className="h-5 rounded-full" style={{ width: `${b.v * 100}%`, background: b.color }} />
                <div className="absolute top-0 h-5 border-l-2 border-dashed border-ink" style={{ left: '50%' }} />
              </div>
            </div>
          ))}
          <p className="text-xs text-muted">Dashed line: 50%, a coin flip.</p>
        </div>
      </ChartCard>
      <Note>Picking the features most correlated with the label using all the data, then cross-validating, lets the test folds influence the model, so pure noise "predicts" coin flips with impressive accuracy. Every data-dependent step (scaling, imputation, feature selection, tuning) must be fitted inside the training folds. scikit-learn's Pipeline exists to make this automatic.</Note>
    </LabFrame>
  );
}

/* -------------------------------- Calibration ------------------------------- */

export function CalibrationLab(props: WidgetProps) {
  const [sharp, setSharp] = useState(num(props, 'overconfidence', 2.2));
  const [T, setT] = useState(1);
  const [seed, reroll] = useSeed();
  const base = useMemo(() => {
    const rng = new Random(seed);
    const n = 3000;
    const z = Array.from({ length: n }, () => rng.normal(0, 1.4));
    const labels = z.map((v) => (rng.next() < sigmoid(v) ? 1 : 0));
    return { z, labels };
  }, [seed]);
  const probs = base.z.map((v) => sigmoid((v * sharp) / T));
  const rel = reliability(probs, base.labels, 10);
  const nll = logLoss(probs, base.labels);
  const brier = probs.reduce((s, p, i) => s + (p - base.labels[i]) ** 2, 0) / probs.length;
  const fitT = () => {
    let best = { T: 1, nll: Infinity };
    for (let t = 0.2; t <= 5; t += 0.02) {
      const l = logLoss(
        base.z.map((v) => sigmoid((v * sharp) / t)),
        base.labels,
      );
      if (l < best.nll) best = { T: t, nll: l };
    }
    setT(Math.round(best.T * 100) / 100);
  };

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Expected calibration error" value={fmt(rel.ece, 3)} tone={rel.ece < 0.03 ? 'good' : 'bad'} />
          <Stat label="Log loss" value={fmt(nll, 3)} />
          <Stat label="Brier score" value={fmt(brier, 3)} />
          <Stat label="Temperature T" value={fmt(T, 2)} tone="brand" />
        </>
      }
      controls={
        <>
          <Slider label="Model overconfidence" value={sharp} min={0.3} max={4} step={0.05} onChange={setSharp} format={(v) => `${fmt(v, 2)}×`} hint="Multiplies the logits: >1 overconfident, <1 underconfident." />
          <Slider label="Temperature T (divides the logits)" value={T} min={0.2} max={5} step={0.01} onChange={setT} format={(v) => fmt(v, 2)} />
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={fitT}>
            Fit T by minimising log loss
          </Button>
          <RerollButton onClick={reroll} label="New data" />
        </>
      }
    >
      <ChartCard title="Reliability diagram: when the model says 80%, is it right 80% of the time?">
        <Plot height={props.compact ? 240 : 280} xDomain={[0, 1]} yDomain={[0, 1]} xLabel="Predicted probability" yLabel="Observed frequency" legend={[{ label: 'Perfect calibration', color: 'var(--am-faint)', dashed: true }, { label: 'Model', color: C.violet }]}>
          {(s) => (
            <>
              <Line s={s} points={[[0, 0], [1, 1]]} color="var(--am-faint)" dashed />
              <Bars s={s} bars={rel.bins.filter((b) => b.n > 0).map((b) => ({ x0: b.lo + 0.01, x1: b.hi - 0.01, y: b.acc }))} color={C.violet} opacity={0.5} />
              <Line s={s} points={rel.bins.filter((b) => b.n > 10).map((b) => [b.conf, b.acc] as [number, number])} color={C.violet} />
              <Dots s={s} points={rel.bins.filter((b) => b.n > 10).map((b) => [b.conf, b.acc] as [number, number])} color={C.violet} r={3.5} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Accuracy says nothing about whether probabilities can be trusted. Modern deep networks tend to be overconfident. Temperature scaling divides every logit by one number T, fitted on held-out data. It fixes calibration without changing any prediction's ranking, so accuracy and AUC stay the same.</Note>
    </LabFrame>
  );
}

/* ---------------------------------- Drift ----------------------------------- */

export function DriftLab(props: WidgetProps) {
  const [shift, setShift] = useState(num(props, 'shift', 0.4));
  const [spread, setSpread] = useState(1);
  const [n, setN] = useState(2000);
  const [mode, setMode] = useState<'snapshot' | 'timeline'>('snapshot');
  const [seed, reroll] = useSeed();
  const res = useMemo(() => {
    const rng = new Random(seed);
    const ref = Array.from({ length: n }, () => rng.normal(0, 1));
    const live = Array.from({ length: n }, () => rng.normal(shift, spread));
    const days = Array.from({ length: 30 }, (_, d) => {
      const frac = d / 29;
      const sample = Array.from({ length: 400 }, () => rng.normal(shift * frac, 1 + (spread - 1) * frac));
      return psi(ref, sample);
    });
    return { ref, live, psi: psi(ref, live), ks: ksStatistic(ref, live), days };
  }, [shift, spread, n, seed]);
  const bins = 40;
  const hr = histogram(res.ref, -4, 4, bins);
  const hl = histogram(res.live, -4, 4, bins);
  const level = res.psi > 0.25 ? 'Major shift' : res.psi > 0.1 ? 'Moderate shift' : 'Stable';
  const alertDay = res.days.findIndex((p) => p > 0.25);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="PSI" value={fmt(res.psi, 3)} tone={res.psi > 0.25 ? 'bad' : res.psi > 0.1 ? 'brand' : 'good'} />
          <Stat label="Verdict" value={level} tone={res.psi > 0.25 ? 'bad' : 'good'} />
          <Stat label="KS statistic" value={fmt(res.ks, 3)} />
          <Stat label="Alert fires on day" value={alertDay >= 0 ? alertDay + 1 : 'never'} />
        </>
      }
      controls={
        <>
          <Segmented value={mode} onChange={setMode} options={[{ value: 'snapshot', label: 'Today vs training' }, { value: 'timeline', label: '30-day trend' }]} />
          <Slider label="Mean shift" value={shift} min={0} max={2} step={0.05} onChange={setShift} format={(v) => fmt(v, 2)} />
          <Slider label="Spread (std. dev.)" value={spread} min={0.5} max={2} step={0.05} onChange={setSpread} format={(v) => fmt(v, 2)} />
          <Slider label="Samples per window" value={n} min={200} max={5000} step={100} onChange={setN} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New samples" />}
    >
      {mode === 'snapshot' ? (
        <ChartCard title="Feature distribution: training data vs live traffic">
          <Plot height={props.compact ? 220 : 260} xDomain={[-4, 4]} yDomain={[0, Math.max(...hr, ...hl) * 1.08]} legend={[{ label: 'Training (reference)', color: C.blue, kind: 'box' }, { label: 'Live', color: C.orange, kind: 'box' }]}>
            {(s) => (
              <>
                <Bars s={s} bars={hr.map((v, i) => ({ x0: -4 + (i * 8) / bins, x1: -4 + ((i + 1) * 8) / bins, y: v }))} color={C.blue} opacity={0.5} gap={1} />
                <Bars s={s} bars={hl.map((v, i) => ({ x0: -4 + (i * 8) / bins, x1: -4 + ((i + 1) * 8) / bins, y: v }))} color={C.orange} opacity={0.5} gap={1} />
              </>
            )}
          </Plot>
        </ChartCard>
      ) : (
        <ChartCard title="Daily PSI as the drift creeps in">
          <Plot height={props.compact ? 220 : 260} xDomain={[1, 30]} yDomain={[0, Math.max(0.35, ...res.days) * 1.1]} xLabel="Day">
            {(s) => (
              <>
                <HLine s={s} y={0.25} color={C.red} label="alert (PSI 0.25)" />
                <HLine s={s} y={0.1} label="watch (0.1)" />
                <Line s={s} xs={res.days.map((_, i) => i + 1)} ys={res.days} color={C.violet} />
              </>
            )}
          </Plot>
        </ChartCard>
      )}
      <Note>Models are trained on yesterday's data and serve today's. The population stability index (PSI) compares binned distributions; a common rule of thumb treats 0.1 as worth a look and 0.25 as a real shift. Drift in an input doesn't always hurt accuracy, so monitor model quality directly too, whenever labels arrive.</Note>
    </LabFrame>
  );
}
