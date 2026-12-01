import { useEffect, useMemo, useState } from 'react';
import { C, Dots, Line, Plot, SERIES, VLine } from '@/components/charts';
import { Button, Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { DATASET_LABELS, makeDataset, trainTestSplit, type Dataset2D, type Labeled } from '@/lib/ml/data';
import {
  boost,
  boostPredict,
  buildTree,
  kmeansInit,
  kmeansStep,
  knnProb,
  lasso,
  logisticProb,
  olsLine,
  pca2,
  polyRow,
  ridge,
  sigmoid,
  solve,
  trainLogistic,
  trainSVM,
  treeProb,
  treeStats,
  type Vec2,
} from '@/lib/ml/models';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';
import { Arrow, ClassPoints, ProbabilityMap } from './viz';

const DOMAIN: [number, number] = [-1.25, 1.25];

function accuracy(data: readonly Labeled[], prob: (x: number, y: number) => number) {
  if (!data.length) return 0;
  return data.filter((d) => (prob(d.x, d.y) >= 0.5 ? 1 : 0) === d.label).length / data.length;
}

/** Dataset picker + noise + size, shared by the classification labs. */
function useClassData(props: WidgetProps, fallback: Dataset2D, n0 = 200) {
  const [kind, setKind] = useState<Dataset2D>(str(props, 'dataset', fallback));
  const [noise, setNoise] = useState(num(props, 'noise', 0.08));
  const [n, setN] = useState(num(props, 'n', n0));
  const [seed, reroll] = useSeed();
  const split = useMemo(() => {
    const rng = new Random(seed);
    return trainTestSplit(makeDataset(kind, n, noise, rng), 0.3, rng);
  }, [kind, n, noise, seed]);
  const controls = (
    <>
      <div>
        <div className="mb-1.5 text-sm font-semibold text-ink-soft">Dataset</div>
        <Segmented size="sm" value={kind} onChange={setKind} options={(Object.keys(DATASET_LABELS) as Dataset2D[]).map((k) => ({ value: k, label: DATASET_LABELS[k] }))} />
      </div>
      <Slider label="Noise" value={noise} min={0} max={0.4} step={0.01} onChange={setNoise} format={(v) => fmt(v, 2)} />
      <Slider label="Points" value={n} min={40} max={400} step={10} onChange={setN} />
    </>
  );
  return { ...split, controls, reroll, kind };
}

function ClassifierPlot({ prob, train, test, compact, highlight }: { prob: (x: number, y: number) => number; train: Labeled[]; test: Labeled[]; compact?: boolean; highlight?: (d: Labeled, i: number) => boolean }) {
  return (
    <Plot
      height={compact ? 280 : 340}
      xDomain={DOMAIN}
      yDomain={DOMAIN}
      legend={[
        { label: 'Class 0', color: C.blue, kind: 'dot' },
        { label: 'Class 1', color: C.orange, kind: 'dot' },
        { label: 'Test points (hollow)', color: 'var(--am-faint)', kind: 'dot' },
      ]}
    >
      {(s) => (
        <>
          <ProbabilityMap s={s} prob={prob} res={compact ? 36 : 44} />
          <ClassPoints s={s} data={train} highlight={highlight} />
          <ClassPoints s={s} data={test} hollow />
        </>
      )}
    </Plot>
  );
}

/* ----------------------------- Linear regression ---------------------------- */

export function LinearRegressionLab(props: WidgetProps) {
  const [slope, setSlope] = useState(num(props, 'slope', 0.5));
  const [intercept, setIntercept] = useState(num(props, 'intercept', 1));
  const [noise, setNoise] = useState(0.35);
  const [showFit, setShowFit] = useState(false);
  const [seed, reroll] = useSeed();
  const pts = useMemo(() => {
    const rng = new Random(seed);
    return Array.from({ length: 30 }, () => {
      const x = rng.uniform(0, 4);
      return [x, 0.8 + 0.9 * x + rng.normal(0, noise * 2)] as [number, number];
    });
  }, [seed, noise]);
  const xs = pts.map((p) => p[0]);
  const ys = pts.map((p) => p[1]);
  const ols = olsLine(xs, ys);
  const mse = (m: number, b: number) => pts.reduce((s, [x, y]) => s + (y - (m * x + b)) ** 2, 0) / pts.length;
  const yourMse = mse(slope, intercept);
  const bestMse = mse(ols.slope, ols.intercept);
  const mean = ys.reduce((s, v) => s + v, 0) / ys.length;
  const r2 = 1 - bestMse / (ys.reduce((s, v) => s + (v - mean) ** 2, 0) / ys.length);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Your MSE" value={fmt(yourMse, 3)} tone={yourMse < bestMse * 1.05 ? 'good' : 'brand'} />
          <Stat label="Least-squares MSE" value={fmt(bestMse, 3)} />
          <Stat label="Best line" value={`y = ${fmt(ols.slope, 2)}x + ${fmt(ols.intercept, 2)}`} />
          <Stat label="R²" value={fmt(r2, 3)} />
        </>
      }
      controls={
        <>
          <Slider label="Your slope" value={slope} min={-1} max={2.5} step={0.01} onChange={setSlope} format={(v) => fmt(v, 2)} />
          <Slider label="Your intercept" value={intercept} min={-2} max={4} step={0.01} onChange={setIntercept} format={(v) => fmt(v, 2)} />
          <Slider label="Noise" value={noise} min={0} max={1} step={0.05} onChange={setNoise} format={(v) => fmt(v, 2)} />
          <Toggle checked={showFit} onChange={setShowFit} label="Show the least-squares line" />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title="Fit a line by hand. The vertical gaps are the residuals.">
        <Plot height={props.compact ? 260 : 320} xDomain={[0, 4]} yDomain={[-1, 6.5]} legend={[{ label: 'Data', color: C.blue, kind: 'dot' }, { label: 'Your line', color: C.orange }, ...(showFit ? [{ label: 'Least squares', color: C.green, dashed: true }] : [])]}>
          {(s) => (
            <>
              {pts.map(([x, y], i) => (
                <line key={i} x1={s.x(x)} x2={s.x(x)} y1={s.y(y)} y2={s.y(slope * x + intercept)} stroke={C.orange} strokeOpacity={0.45} strokeWidth={1.5} />
              ))}
              <Line s={s} points={[[0, intercept], [4, slope * 4 + intercept]]} color={C.orange} width={2.5} />
              {showFit && <Line s={s} points={[[0, ols.intercept], [4, ols.slope * 4 + ols.intercept]]} color={C.green} dashed />}
              <Dots s={s} points={pts} color={C.blue} r={4} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Mean squared error averages the squared residuals. Least squares finds the one line that minimises it, which has a closed form: w = (XᵀX)⁻¹Xᵀy. Gradient descent on the same loss lands in the same place.</Note>
    </LabFrame>
  );
}

/* ------------------------------ Bias–variance ------------------------------ */

export function BiasVariance(props: WidgetProps) {
  const [degree, setDegree] = useState(num(props, 'degree', 3));
  const [logLambda, setLogLambda] = useState(num(props, 'logLambda', -8));
  const [n, setN] = useState(30);
  const [noise, setNoise] = useState(0.3);
  const [seed, reroll] = useSeed();
  const truth = (x: number) => Math.sin(2 * Math.PI * x);
  const lambda = logLambda <= -8 ? 0 : 10 ** logLambda;

  const res = useMemo(() => {
    const rng = new Random(seed);
    const sample = (k: number) =>
      Array.from({ length: k }, () => {
        const x = rng.next();
        return [x, truth(x) + rng.normal(0, noise)] as [number, number];
      });
    const train = sample(n);
    const test = sample(400);
    const fit = (deg: number) => {
      const w = ridge(
        train.map(([x]) => polyRow(x, deg)),
        train.map(([, y]) => y),
        lambda * n,
      );
      const predict = (x: number) => polyRow(x, deg).reduce((s, v, i) => s + v * w[i], 0);
      const mse = (pts: [number, number][]) => pts.reduce((s, [x, y]) => s + (predict(x) - y) ** 2, 0) / pts.length;
      return { predict, train: mse(train), test: mse(test) };
    };
    const errs = Array.from({ length: 16 }, (_, d) => ({ d, ...fit(d) }));
    return { train, cur: fit(degree), errs };
  }, [degree, n, noise, seed, lambda]);

  const xs = Array.from({ length: 201 }, (_, i) => i / 200);
  const best = res.errs.reduce((a, b) => (b.test < a.test ? b : a));
  const cap = (v: number) => Math.min(v, 3);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Training error (MSE)" value={fmt(res.cur.train, 3)} />
          <Stat label="Test error (MSE)" value={fmt(res.cur.test, 3)} tone={res.cur.test > best.test * 1.5 ? 'bad' : 'brand'} />
          <Stat label="Best degree on test data" value={best.d} />
          <Stat label="Irreducible noise σ²" value={fmt(noise * noise, 3)} />
        </>
      }
      controls={
        <>
          <Slider label="Polynomial degree (model capacity)" value={degree} min={0} max={15} onChange={setDegree} />
          <Slider label="Ridge penalty λ (log₁₀)" value={logLambda} min={-8} max={1} step={0.25} onChange={setLogLambda} format={(v) => (v <= -8 ? 'off' : `10^${fmt(v, 2)}`)} hint="Shrinks the weights; tames high degrees." />
          <Slider label="Training points" value={n} min={10} max={300} step={5} onChange={setN} />
          <Slider label="Noise σ" value={noise} min={0.05} max={1} step={0.05} onChange={setNoise} format={(v) => fmt(v, 2)} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title="Fit to the training data">
        <Plot height={props.compact ? 240 : 290} xDomain={[0, 1]} yDomain={[-2.2, 2.2]} legend={[{ label: 'Training data', color: C.blue, kind: 'dot' }, { label: 'True function', color: 'var(--am-faint)', dashed: true }, { label: `Degree-${degree} fit`, color: C.orange }]}>
          {(s) => (
            <>
              <Line s={s} xs={xs} ys={xs.map(truth)} color="var(--am-faint)" dashed />
              <Dots s={s} points={res.train} color={C.blue} r={3.5} />
              <Line s={s} xs={xs} ys={xs.map((x) => Math.max(-3, Math.min(3, res.cur.predict(x))))} color={C.orange} width={2.5} />
            </>
          )}
        </Plot>
      </ChartCard>
      <ChartCard title="Error vs. model complexity (capped at 3)">
        <Plot
          height={180}
          xDomain={[0, 15]}
          yDomain={[0, Math.min(3, Math.max(...res.errs.map((e) => cap(e.test)))) * 1.1]}
          xLabel="Polynomial degree"
          legend={[{ label: 'Training error', color: C.blue }, { label: 'Test error', color: C.orange }]}
          crosshair={(x) => {
            const e = res.errs[Math.max(0, Math.min(15, Math.round(x)))];
            return { x: e.d, title: `Degree ${e.d}`, rows: [{ label: 'train', value: fmt(e.train, 3), color: C.blue }, { label: 'test', value: fmt(e.test, 3), color: C.orange }] };
          }}
        >
          {(s) => (
            <>
              <Line s={s} points={res.errs.map((e) => [e.d, cap(e.train)] as [number, number])} color={C.blue} />
              <Line s={s} points={res.errs.map((e) => [e.d, cap(e.test)] as [number, number])} color={C.orange} />
              <VLine s={s} x={degree} label="selected" />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Training error always falls as the model grows more flexible; test error falls and then rises once the model starts fitting noise. Add training points or a ridge penalty and the high-degree fits calm down.</Note>
    </LabFrame>
  );
}

/* ------------------------------ Regularisation ----------------------------- */

const REG_FEATURES = ['x₁ (strong)', 'x₂ (medium)', 'x₃ (twin of x₁)', 'x₄ (weak)', 'x₅ (noise)', 'x₆ (noise)', 'x₇ (noise)', 'x₈ (noise)'];

export function RegularizationLab(props: WidgetProps) {
  const [penalty, setPenalty] = useState<'l1' | 'l2'>(str(props, 'penalty', 'l1'));
  const [logLambda, setLogLambda] = useState(-1);
  const [seed, reroll] = useSeed();
  const data = useMemo(() => {
    const rng = new Random(seed);
    const make = (n: number) => {
      const X = Array.from({ length: n }, () => {
        const a = rng.normal(0, 1);
        return [a, rng.normal(0, 1), a * 0.9 + rng.normal(0, 0.44), rng.normal(0, 1), rng.normal(0, 1), rng.normal(0, 1), rng.normal(0, 1), rng.normal(0, 1)];
      });
      const y = X.map((r) => 2 * r[0] + 1 * r[1] + 0.3 * r[3] + rng.normal(0, 1));
      return { X, y };
    };
    return { train: make(60), test: make(500) };
  }, [seed]);
  const grid = useMemo(() => Array.from({ length: 41 }, (_, i) => -3 + (i * 4) / 40), []);
  const fitAt = useMemo(() => {
    const { X, y } = data.train;
    const n = X.length;
    return (logL: number) => {
      const l = 10 ** logL;
      if (penalty === 'l1') return lasso(X, y, l, 400);
      const G = Array.from({ length: 8 }, (_, a) => Array.from({ length: 8 }, (_, b) => X.reduce((s, r) => s + r[a] * r[b], 0) / n + (a === b ? l : 0)));
      const v = Array.from({ length: 8 }, (_, a) => X.reduce((s, r, i) => s + r[a] * y[i], 0) / n);
      return solve(G, v);
    };
  }, [data, penalty]);
  const paths = useMemo(() => grid.map(fitAt), [grid, fitAt]);
  const w = fitAt(logLambda);
  const mse = (set: { X: number[][]; y: number[] }) => set.X.reduce((s, r, i) => s + (set.y[i] - r.reduce((a, v, j) => a + v * w[j], 0)) ** 2, 0) / set.X.length;
  const nonzero = w.filter((v) => Math.abs(v) > 1e-6).length;
  const all = paths.flat();

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Non-zero weights" value={`${nonzero} of 8`} tone="brand" />
          <Stat label="Training MSE" value={fmt(mse(data.train), 3)} />
          <Stat label="Test MSE" value={fmt(mse(data.test), 3)} />
          <Stat label="λ" value={fmt(10 ** logLambda, 3)} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Penalty</div>
            <Segmented value={penalty} onChange={setPenalty} options={[{ value: 'l1', label: 'L1 (lasso)' }, { value: 'l2', label: 'L2 (ridge)' }]} />
          </div>
          <Slider label="Penalty strength log₁₀ λ" value={logLambda} min={-3} max={1} step={0.05} onChange={setLogLambda} format={(v) => fmt(v, 2)} />
          <div className="space-y-1 text-xs text-muted">
            {REG_FEATURES.map((f, i) => (
              <div key={f} className="flex items-center gap-2">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: SERIES[i % SERIES.length] }} />
                <span className="flex-1">{f}</span>
                <span className="font-mono text-ink tabular">{fmt(w[i], 2)}</span>
              </div>
            ))}
          </div>
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title="Coefficient paths: each weight as the penalty grows">
        <Plot height={props.compact ? 260 : 320} xDomain={[-3, 1]} yDomain={[Math.min(-0.3, ...all) - 0.1, Math.max(...all) + 0.2]} xLabel="log₁₀ λ" yLabel="weight">
          {(s) => (
            <>
              {Array.from({ length: 8 }, (_, j) => (
                <Line key={j} s={s} xs={grid} ys={paths.map((p) => p[j])} color={SERIES[j % SERIES.length]} width={j < 4 ? 2.2 : 1.4} />
              ))}
              <VLine s={s} x={logLambda} label="current λ" />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>L1 drives weights to exactly zero one by one, so it selects features; L2 shrinks every weight smoothly but almost never to zero. Watch the twins x₁ and x₃: ridge shares the credit between them, while lasso tends to keep one and drop the other.</Note>
    </LabFrame>
  );
}

/* --------------------------- Logistic regression --------------------------- */

export function LogisticLab(props: WidgetProps) {
  const data = useClassData(props, 'blobs');
  const [quad, setQuad] = useState(false);
  const [lr, setLr] = useState(1);
  const [epochs, setEpochs] = useState(200);
  const [l2, setL2] = useState(0);
  const model = useMemo(() => trainLogistic(data.train, { map: quad ? 'quadratic' : 'linear', lr, epochs, l2 }), [data.train, quad, lr, epochs, l2]);
  const prob = (x: number, y: number) => logisticProb(model, x, y);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Training accuracy" value={pct(accuracy(data.train, prob), 0)} />
          <Stat label="Test accuracy" value={pct(accuracy(data.test, prob), 0)} tone="brand" />
          <Stat label="Final log loss" value={fmt(model.losses[model.losses.length - 1] ?? 0, 3)} />
          <Stat label="Weights" value={model.w.length} />
        </>
      }
      controls={
        <>
          {data.controls}
          <Toggle checked={quad} onChange={setQuad} label="Add squared features (x², y², xy)" description="Lets a linear model draw curved boundaries." />
          <Slider label="Learning rate" value={lr} min={0.05} max={5} step={0.05} onChange={setLr} format={(v) => fmt(v, 2)} />
          <Slider label="Epochs" value={epochs} min={1} max={1000} onChange={setEpochs} />
          <Slider label="L2 penalty" value={l2} min={0} max={0.5} step={0.005} onChange={setL2} format={(v) => fmt(v, 3)} />
        </>
      }
      actions={<RerollButton onClick={data.reroll} label="New data" />}
    >
      <ChartCard title="Predicted probability of class 1">
        <ClassifierPlot prob={prob} train={data.train} test={data.test} compact={props.compact} />
      </ChartCard>
      <ChartCard title="Training loss by epoch">
        <Plot height={140} xDomain={[0, Math.max(1, model.losses.length - 1)]} yDomain={[0, Math.max(0.75, ...model.losses)]} xLabel="Epoch">
          {(s) => <Line s={s} xs={model.losses.map((_, i) => i)} ys={model.losses} color={C.orange} />}
        </Plot>
      </ChartCard>
      <Note>Logistic regression draws a straight boundary where w·x + b = 0. It nails the blobs, fails on circles, moons and XOR, and succeeds again once you hand it squared features. Feature engineering does what extra layers do in a neural network.</Note>
    </LabFrame>
  );
}

/* ------------------------------------ k-NN ---------------------------------- */

export function KnnLab(props: WidgetProps) {
  const data = useClassData(props, 'moons', 160);
  const [k, setK] = useState(num(props, 'k', 5));
  const prob = (x: number, y: number) => knnProb(data.train, k, x, y);
  const curve = useMemo(
    () =>
      Array.from({ length: 16 }, (_, i) => {
        const kk = 2 * i + 1;
        return { k: kk, train: accuracy(data.train, (x, y) => knnProb(data.train, kk, x, y)), test: accuracy(data.test, (x, y) => knnProb(data.train, kk, x, y)) };
      }),
    [data.train, data.test],
  );

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="k" value={k} tone="brand" />
          <Stat label="Training accuracy" value={pct(accuracy(data.train, prob), 0)} />
          <Stat label="Test accuracy" value={pct(accuracy(data.test, prob), 0)} tone="brand" />
          <Stat label="Best k on test" value={curve.reduce((a, b) => (b.test > a.test ? b : a)).k} />
        </>
      }
      controls={
        <>
          {data.controls}
          <Slider label="Neighbours k" value={k} min={1} max={31} step={2} onChange={setK} />
        </>
      }
      actions={<RerollButton onClick={data.reroll} label="New data" />}
    >
      <ChartCard title={`Vote of the ${k} nearest training points`}>
        <ClassifierPlot prob={prob} train={data.train} test={data.test} compact={props.compact} />
      </ChartCard>
      <ChartCard title="Accuracy vs k">
        <Plot height={150} xDomain={[1, 31]} yDomain={[0.4, 1.02]} xLabel="k" yFormat={(v) => pct(v, 0)} legend={[{ label: 'Train', color: C.blue }, { label: 'Test', color: C.orange }]}>
          {(s) => (
            <>
              <Line s={s} points={curve.map((c) => [c.k, c.train] as [number, number])} color={C.blue} />
              <Line s={s} points={curve.map((c) => [c.k, c.test] as [number, number])} color={C.orange} />
              <VLine s={s} x={k} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>With k = 1 every training point is classified perfectly (it is its own nearest neighbour), but the boundary is jagged and overfits. Larger k smooths the boundary. Too large and it washes out the real structure.</Note>
    </LabFrame>
  );
}

/* ------------------------------ Decision trees ------------------------------ */

export function TreeLab(props: WidgetProps) {
  const data = useClassData(props, 'xor');
  const [depth, setDepth] = useState(num(props, 'depth', 3));
  const [minLeaf, setMinLeaf] = useState(1);
  const tree = useMemo(() => buildTree(data.train, depth, minLeaf), [data.train, depth, minLeaf]);
  const prob = (x: number, y: number) => treeProb(tree, x, y);
  const st = treeStats(tree);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Leaves" value={st.leaves} />
          <Stat label="Depth used" value={st.depth} />
          <Stat label="Training accuracy" value={pct(accuracy(data.train, prob), 0)} />
          <Stat label="Test accuracy" value={pct(accuracy(data.test, prob), 0)} tone="brand" />
        </>
      }
      controls={
        <>
          {data.controls}
          <Slider label="Maximum depth" value={depth} min={0} max={12} onChange={setDepth} />
          <Slider label="Minimum points per leaf" value={minLeaf} min={1} max={30} onChange={setMinLeaf} />
        </>
      }
      actions={<RerollButton onClick={data.reroll} label="New data" />}
    >
      <ChartCard title="Axis-aligned regions carved by greedy Gini splits">
        <ClassifierPlot prob={prob} train={data.train} test={data.test} compact={props.compact} />
      </ChartCard>
      <Note>Each split is the single cut that most reduces impurity right now. On XOR no first cut helps, so the greedy tree wastes splits on edges and needs extra depth. Deep trees memorise noise, which is why forests average many of them and boosting keeps each one shallow.</Note>
    </LabFrame>
  );
}

/* ----------------------------- Gradient boosting ---------------------------- */

export function BoostingLab(props: WidgetProps) {
  const [trees, setTrees] = useState(num(props, 'trees', 10));
  const [lr, setLr] = useState(num(props, 'lr', 0.3));
  const [seed, reroll] = useSeed();
  const truth = (x: number) => Math.sin(6 * x) * 0.8 + x;
  const sets = useMemo(() => {
    const rng = new Random(seed);
    const make = (n: number) => {
      const xs = Array.from({ length: n }, () => rng.next());
      return { xs, ys: xs.map((x) => truth(x) + rng.normal(0, 0.18)) };
    };
    return { train: make(60), test: make(400) };
  }, [seed]);
  const model = useMemo(() => boost(sets.train.xs, sets.train.ys, 200, lr), [sets, lr]);
  const grid = Array.from({ length: 201 }, (_, i) => i / 200);
  const mse = (set: { xs: number[]; ys: number[] }, k: number) => set.xs.reduce((s, x, i) => s + (boostPredict(model, x, k) - set.ys[i]) ** 2, 0) / set.xs.length;
  const curve = useMemo(() => Array.from({ length: 41 }, (_, i) => ({ k: i * 5, train: mse(sets.train, i * 5), test: mse(sets.test, i * 5) })), [model, sets]); // eslint-disable-line react-hooks/exhaustive-deps
  const last = trees > 0 ? model.stumps[trees - 1] : null;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Trees (stumps)" value={trees} tone="brand" />
          <Stat label="Training MSE" value={fmt(mse(sets.train, trees), 3)} />
          <Stat label="Test MSE" value={fmt(mse(sets.test, trees), 3)} />
          <Stat label="Best tree count on test" value={curve.reduce((a, b) => (b.test < a.test ? b : a)).k} />
        </>
      }
      controls={
        <>
          <Slider label="Number of trees" value={trees} min={0} max={200} onChange={setTrees} />
          <Slider label="Learning rate (shrinkage)" value={lr} min={0.02} max={1} step={0.02} onChange={setLr} format={(v) => fmt(v, 2)} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title="Each new stump fits what the ensemble still gets wrong">
        <Plot height={props.compact ? 250 : 300} xDomain={[0, 1]} yDomain={[-1.2, 2.4]} legend={[{ label: 'Training data', color: C.blue, kind: 'dot' }, { label: 'Ensemble prediction', color: C.orange }, ...(last ? [{ label: 'Latest stump (scaled)', color: C.green }] : [])]}>
          {(s) => (
            <>
              <Dots s={s} points={sets.train.xs.map((x, i) => [x, sets.train.ys[i]] as [number, number])} color={C.blue} r={3.4} />
              <Line s={s} xs={grid} ys={grid.map((x) => boostPredict(model, x, trees))} color={C.orange} width={2.5} />
              {last && <Line s={s} xs={grid} ys={grid.map((x) => lr * (x <= last.threshold ? last.left : last.right))} color={C.green} width={1.6} />}
            </>
          )}
        </Plot>
      </ChartCard>
      <ChartCard title="Error vs number of trees">
        <Plot height={150} xDomain={[0, 200]} yDomain={[0, Math.max(...curve.map((c) => c.test)) * 1.05]} xLabel="Trees" legend={[{ label: 'Train', color: C.blue }, { label: 'Test', color: C.orange }]}>
          {(s) => (
            <>
              <Line s={s} points={curve.map((c) => [c.k, c.train] as [number, number])} color={C.blue} />
              <Line s={s} points={curve.map((c) => [c.k, c.test] as [number, number])} color={C.orange} />
              <VLine s={s} x={trees} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Boosting builds a strong model out of weak ones: each stump is fitted to the residuals (for squared loss, the negative gradient) and added with a small learning rate. Smaller rates need more trees but usually generalise better. Training error keeps falling, so pick the tree count on validation data.</Note>
    </LabFrame>
  );
}

/* ----------------------------------- SVM ------------------------------------ */

export function SvmLab(props: WidgetProps) {
  const data = useClassData(props, 'circles', 140);
  const [kernel, setKernel] = useState<'linear' | 'rbf'>(str(props, 'kernel', 'rbf'));
  const [logC, setLogC] = useState(1);
  const [logGamma, setLogGamma] = useState(0.5);
  const model = useMemo(() => trainSVM(data.train, { kernel, C: 10 ** logC, gamma: 10 ** logGamma, iters: 3000, rng: new Random(7) }), [data.train, kernel, logC, logGamma]);
  const prob = (x: number, y: number) => sigmoid(3 * model.decision(x, y));
  const support = new Set(model.support);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Support vectors" value={`${model.support.length} of ${data.train.length}`} />
          <Stat label="Training accuracy" value={pct(accuracy(data.train, prob), 0)} />
          <Stat label="Test accuracy" value={pct(accuracy(data.test, prob), 0)} tone="brand" />
          <Stat label="Kernel" value={kernel === 'rbf' ? 'RBF (Gaussian)' : 'Linear'} />
        </>
      }
      controls={
        <>
          {data.controls}
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Kernel</div>
            <Segmented value={kernel} onChange={setKernel} options={[{ value: 'linear', label: 'Linear' }, { value: 'rbf', label: 'RBF' }]} />
          </div>
          <Slider label="C (log₁₀): penalty for margin violations" value={logC} min={-2} max={3} step={0.1} onChange={setLogC} format={(v) => fmt(10 ** v, 2)} />
          {kernel === 'rbf' && <Slider label="γ (log₁₀): how local each point's influence is" value={logGamma} min={-1} max={2} step={0.1} onChange={setLogGamma} format={(v) => fmt(10 ** v, 2)} />}
        </>
      }
      actions={<RerollButton onClick={data.reroll} label="New data" />}
    >
      <ChartCard title="Decision function (support vectors outlined)">
        <ClassifierPlot prob={prob} train={data.train} test={data.test} compact={props.compact} highlight={(_, i) => support.has(i)} />
      </ChartCard>
      <Note>Only the support vectors (outlined) shape the boundary; the rest could move without changing it. The RBF kernel compares points by distance, so it can draw circles. Large γ makes each point's influence tiny and local (overfitting); small C allows a wider, softer margin.</Note>
    </LabFrame>
  );
}

/* ---------------------------------- k-means --------------------------------- */

export function KMeansLab(props: WidgetProps) {
  const [k, setK] = useState(num(props, 'k', 3));
  const [trueK, setTrueK] = useState(4);
  const [init, setInit] = useState<'random' | 'plusplus'>('plusplus');
  const [seed, reroll] = useSeed();
  const pts = useMemo(() => {
    const rng = new Random(seed);
    const centres: Vec2[] = Array.from({ length: trueK }, () => [rng.uniform(-0.9, 0.9), rng.uniform(-0.9, 0.9)]);
    return Array.from({ length: 240 }, (_, i) => {
      const c = centres[i % trueK];
      return [c[0] + rng.normal(0, 0.14), c[1] + rng.normal(0, 0.14)] as Vec2;
    });
  }, [seed, trueK]);
  const [state, setState] = useState<{ centroids: Vec2[]; assign: number[]; inertia: number; iter: number }>({ centroids: [], assign: [], inertia: 0, iter: 0 });
  const restart = () => {
    const cs = kmeansInit(pts, k, init, new Random(Math.floor(Math.random() * 1e9)));
    const first = kmeansStep(pts, cs);
    setState({ centroids: cs, assign: first.assign, inertia: first.inertia, iter: 0 });
  };
  useEffect(restart, [pts, k, init]); // eslint-disable-line react-hooks/exhaustive-deps
  const step = () => {
    const r = kmeansStep(pts, state.centroids);
    setState({ centroids: r.centroids, assign: r.assign, inertia: r.inertia, iter: state.iter + 1 });
  };
  const elbow = useMemo(
    () =>
      Array.from({ length: 8 }, (_, i) => {
        let cs = kmeansInit(pts, i + 1, 'plusplus', new Random(i + 3));
        let inertia = 0;
        for (let t = 0; t < 25; t++) {
          const r = kmeansStep(pts, cs);
          cs = r.centroids;
          inertia = r.inertia;
        }
        return [i + 1, inertia] as [number, number];
      }),
    [pts],
  );

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Iterations" value={state.iter} />
          <Stat label="Inertia (within-cluster SS)" value={fmt(state.inertia, 2)} tone="brand" />
          <Stat label="Clusters k" value={k} />
          <Stat label="True blobs" value={trueK} />
        </>
      }
      controls={
        <>
          <Slider label="k (clusters to find)" value={k} min={1} max={8} onChange={setK} />
          <Slider label="True number of blobs" value={trueK} min={2} max={6} onChange={setTrueK} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Initialisation</div>
            <Segmented value={init} onChange={setInit} options={[{ value: 'random', label: 'Random points' }, { value: 'plusplus', label: 'k-means++' }]} />
          </div>
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={step}>
            Step
          </Button>
          <Button variant="secondary" size="sm" onClick={restart}>
            Re-initialise
          </Button>
          <RerollButton onClick={reroll} label="New data" />
        </>
      }
    >
      <ChartCard title="Assign to the nearest centroid, then move each centroid to its cluster's mean">
        <Plot height={props.compact ? 280 : 330} xDomain={DOMAIN} yDomain={DOMAIN}>
          {(s) => (
            <>
              {pts.map((p, i) => (
                <circle key={i} cx={s.x(p[0])} cy={s.y(p[1])} r={3.2} fill={SERIES[(state.assign[i] ?? 0) % SERIES.length]} fillOpacity={0.75} />
              ))}
              {state.centroids.map((c, j) => (
                <g key={j}>
                  <circle cx={s.x(c[0])} cy={s.y(c[1])} r={9} fill={SERIES[j % SERIES.length]} stroke="var(--am-ink)" strokeWidth={2.5} />
                  <text x={s.x(c[0])} y={s.y(c[1])} dy="0.35em" textAnchor="middle" fontSize={10} fontWeight={800} fill="var(--am-surface)">
                    ×
                  </text>
                </g>
              ))}
            </>
          )}
        </Plot>
      </ChartCard>
      <ChartCard title="The elbow method: inertia after convergence for each k">
        <Plot height={140} xDomain={[1, 8]} yDomain={[0, Math.max(...elbow.map((e) => e[1])) * 1.05]} xLabel="k">
          {(s) => (
            <>
              <Line s={s} points={elbow} color={C.violet} />
              <Dots s={s} points={elbow} color={C.violet} r={3.5} />
              <VLine s={s} x={trueK} label="true" />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Every step can only lower the inertia, so k-means always converges, but to a local optimum that depends on the start. Try random initialisation a few times and you'll see two centroids share a blob; k-means++ spreads the starting points out. Inertia always falls with more k, so look for the elbow.</Note>
    </LabFrame>
  );
}

/* ----------------------------------- PCA ------------------------------------ */

export function PcaLab(props: WidgetProps) {
  const [angle, setAngle] = useState(num(props, 'angle', 30));
  const [ratio, setRatio] = useState(num(props, 'ratio', 0.3));
  const [project, setProject] = useState(false);
  const [seed, reroll] = useSeed();
  const pts = useMemo(() => {
    const rng = new Random(seed);
    const a = (angle * Math.PI) / 180;
    return Array.from({ length: 200 }, () => {
      const u = rng.normal(0, 0.45);
      const v = rng.normal(0, 0.45 * ratio);
      return [u * Math.cos(a) - v * Math.sin(a), u * Math.sin(a) + v * Math.cos(a)] as Vec2;
    });
  }, [seed, angle, ratio]);
  const p = pca2(pts);
  const [v1, v2] = p.vectors;
  const total = p.values[0] + p.values[1];
  const proj = pts.map((q) => {
    const t = (q[0] - p.mean[0]) * v1[0] + (q[1] - p.mean[1]) * v1[1];
    return [p.mean[0] + t * v1[0], p.mean[1] + t * v1[1]] as Vec2;
  });
  const recon = pts.reduce((s, q, i) => s + (q[0] - proj[i][0]) ** 2 + (q[1] - proj[i][1]) ** 2, 0) / pts.length;
  const L = 1.4;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Variance on PC1" value={pct(p.values[0] / total, 1)} tone="brand" />
          <Stat label="Variance on PC2" value={pct(p.values[1] / total, 1)} />
          <Stat label="PC1 direction" value={`(${fmt(v1[0], 2)}, ${fmt(v1[1], 2)})`} />
          <Stat label="Reconstruction error (1 PC)" value={fmt(recon, 4)} />
        </>
      }
      controls={
        <>
          <Slider label="Cloud angle" value={angle} min={-90} max={90} onChange={setAngle} format={(v) => `${v}°`} />
          <Slider label="Width ratio (minor/major)" value={ratio} min={0.02} max={1} step={0.02} onChange={setRatio} format={(v) => fmt(v, 2)} />
          <Toggle checked={project} onChange={setProject} label="Project onto PC1" description="Keep one number per point instead of two." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <ChartCard title="Principal components: the directions of greatest variance">
        <Plot height={props.compact ? 280 : 330} xDomain={[-L, L]} yDomain={[-L, L]} legend={[{ label: 'Data', color: C.blue, kind: 'dot' }, { label: 'PC1', color: C.orange }, { label: 'PC2', color: C.green }, ...(project ? [{ label: 'Projection', color: C.violet, kind: 'dot' as const }] : [])]}>
          {(s) => (
            <>
              {project && pts.map((q, i) => <line key={i} x1={s.x(q[0])} y1={s.y(q[1])} x2={s.x(proj[i][0])} y2={s.y(proj[i][1])} stroke={C.violet} strokeOpacity={0.35} />)}
              <Dots s={s} points={pts} color={C.blue} r={2.8} opacity={project ? 0.35 : 0.85} />
              {project && <Dots s={s} points={proj} color={C.violet} r={2.6} />}
              <Arrow s={s} from={p.mean} to={[p.mean[0] + v1[0] * 2 * Math.sqrt(p.values[0]), p.mean[1] + v1[1] * 2 * Math.sqrt(p.values[0])]} color={C.orange} width={3} label="PC1" />
              <Arrow s={s} from={p.mean} to={[p.mean[0] + v2[0] * 2 * Math.sqrt(p.values[1]), p.mean[1] + v2[1] * 2 * Math.sqrt(p.values[1])]} color={C.green} width={3} label="PC2" />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>PCA finds the eigenvectors of the covariance matrix. Arrows are scaled by two standard deviations along each direction. When the cloud is thin, one component explains almost everything, so you can drop a dimension and lose very little. That is dimensionality reduction.</Note>
    </LabFrame>
  );
}
