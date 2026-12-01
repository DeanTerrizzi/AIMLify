import { useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import { Bars, C, Dots, Line, Plot, SERIES } from '@/components/charts';
import { Button, Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useInterval, useSeed } from '@/lib/hooks';
import { DATASET_LABELS, makeDataset, trainTestSplit, type Dataset2D } from '@/lib/ml/data';
import { conv2d, countParams, createMLP, deepStats, neuronTrace, optimize, OPTIMIZER_LABELS, predictProb, SURFACES, trainStep, type Act, type Init, type MLP, type Optimizer, type SurfaceId } from '@/lib/ml/neural';
import { convOut } from '@/lib/drills';
import { Random } from '@/lib/random';
import { cn } from '@/lib/util';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';
import { CellGrid, ClassPoints, FieldMap, ProbabilityMap } from './viz';

const DOMAIN: [number, number] = [-1.25, 1.25];

/* ------------------------- Neural network playground ------------------------ */

export function NNPlayground(props: WidgetProps) {
  const [kind, setKind] = useState<Dataset2D>(str(props, 'dataset', 'circles'));
  const [layers, setLayers] = useState(num(props, 'layers', 2));
  const [width, setWidth] = useState(num(props, 'width', 6));
  const [act, setAct] = useState<Act>(str(props, 'activation', 'tanh'));
  const [lr, setLr] = useState(num(props, 'lr', 0.3));
  const [noise, setNoise] = useState(0.05);
  const [seed, reroll] = useSeed();
  const [running, setRunning] = useState(false);
  const [, setTick] = useState(0);
  const split = useMemo(() => {
    const rng = new Random(seed);
    return trainTestSplit(makeDataset(kind, 240, noise, rng), 0.3, rng);
  }, [kind, noise, seed]);
  const sizes = useMemo(() => [2, ...Array.from({ length: layers }, () => width), 1], [layers, width]);
  const netRef = useRef<MLP | null>(null);
  const hist = useRef<{ epoch: number; train: number; test: number }[]>([]);
  const epochRef = useRef(0);
  const keyRef = useRef('');
  const key = `${sizes.join('-')}|${act}|${seed}|${kind}|${noise}`;
  if (keyRef.current !== key || !netRef.current) {
    keyRef.current = key;
    netRef.current = createMLP(sizes, act, new Random(seed + 99));
    hist.current = [];
    epochRef.current = 0;
  }
  const net = netRef.current;
  const xs = split.train.map((d) => [d.x, d.y]);
  const ys = split.train.map((d) => d.label);
  const loss = (set: typeof split.train) => set.reduce((s, d) => {
    const p = Math.min(1 - 1e-9, Math.max(1e-9, predictProb(net, [d.x, d.y])));
    return s - (d.label ? Math.log(p) : Math.log(1 - p));
  }, 0) / Math.max(1, set.length);
  const acc = (set: typeof split.train) => set.filter((d) => (predictProb(net, [d.x, d.y]) >= 0.5 ? 1 : 0) === d.label).length / Math.max(1, set.length);

  const reset = () => {
    netRef.current = createMLP(sizes, act, new Random(Math.floor(Math.random() * 1e9)));
    hist.current = [];
    epochRef.current = 0;
    setTick((t) => t + 1);
  };

  // Each tick trains four epochs of mini-batch SGD (batches of 16), then records the losses.
  useInterval(
    () => {
      const rng = new Random(epochRef.current + 1);
      for (let e = 0; e < 4; e++) {
        const order = rng.shuffle(xs.map((_, i) => i));
        for (let b = 0; b < order.length; b += 16) {
          const idx = order.slice(b, b + 16);
          trainStep(net, idx.map((i) => xs[i]), idx.map((i) => ys[i]), lr);
        }
        epochRef.current++;
      }
      hist.current.push({ epoch: epochRef.current, train: loss(split.train), test: loss(split.test) });
      if (hist.current.length > 300) hist.current = hist.current.filter((_, i) => i % 2 === 0);
      setTick((t) => t + 1);
    },
    running ? 80 : null,
  );

  const points = hist.current;
  const epoch = epochRef.current;
  const ymax = Math.max(0.8, ...points.map((p) => Math.max(p.train, p.test)));

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Epoch" value={epoch} />
          <Stat label="Training loss" value={fmt(loss(split.train), 3)} />
          <Stat label="Test accuracy" value={pct(acc(split.test), 0)} tone="brand" />
          <Stat label="Parameters" value={countParams(sizes)} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Dataset</div>
            <Segmented size="sm" value={kind} onChange={setKind} options={(Object.keys(DATASET_LABELS) as Dataset2D[]).map((k) => ({ value: k, label: DATASET_LABELS[k] }))} />
          </div>
          <Slider label="Hidden layers" value={layers} min={0} max={4} onChange={setLayers} />
          <Slider label="Neurons per layer" value={width} min={1} max={10} onChange={setWidth} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Activation</div>
            <Segmented size="sm" value={act} onChange={setAct} options={[{ value: 'tanh', label: 'tanh' }, { value: 'relu', label: 'ReLU' }, { value: 'sigmoid', label: 'sigmoid' }, { value: 'linear', label: 'none' }]} />
          </div>
          <Slider label="Learning rate" value={lr} min={0.01} max={2} step={0.01} onChange={setLr} format={(v) => fmt(v, 2)} />
          <Slider label="Noise" value={noise} min={0} max={0.3} step={0.01} onChange={setNoise} format={(v) => fmt(v, 2)} />
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => setRunning((r) => !r)}>
            {running ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {running ? 'Pause' : 'Train'}
          </Button>
          <Button variant="secondary" size="sm" onClick={reset}>
            <RotateCcw className="h-4 w-4" /> New weights
          </Button>
          <RerollButton onClick={reroll} label="New data" />
        </>
      }
    >
      <ChartCard title={`Network ${sizes.join(' → ')}: predicted probability of class 1`}>
        <Plot height={props.compact ? 280 : 330} xDomain={DOMAIN} yDomain={DOMAIN}>
          {(s) => (
            <>
              <ProbabilityMap s={s} prob={(x, y) => predictProb(net, [x, y])} res={props.compact ? 30 : 38} />
              <ClassPoints s={s} data={split.train} r={3.2} />
              <ClassPoints s={s} data={split.test} r={3.2} hollow />
            </>
          )}
        </Plot>
      </ChartCard>
      <ChartCard title="Loss while training">
        <Plot height={140} xDomain={[0, Math.max(10, epoch)]} yDomain={[0, ymax]} xLabel="Epoch" legend={[{ label: 'Train', color: C.blue }, { label: 'Test', color: C.orange }]}>
          {(s) => (
            <>
              <Line s={s} points={points.map((p) => [p.epoch, p.train] as [number, number])} color={C.blue} />
              <Line s={s} points={points.map((p) => [p.epoch, p.test] as [number, number])} color={C.orange} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>With no hidden layers (or no activation) the network is logistic regression and can only draw straight lines. Add a hidden layer with a nonlinearity and it can bend the boundary around circles and spirals. Too high a learning rate makes the loss jump around; too many neurons on noisy data starts to overfit.</Note>
    </LabFrame>
  );
}

/* ------------------------------ Backprop by hand ----------------------------- */

function GraphNode({ x, y, label, value, grad, wide }: { x: number; y: number; label: string; value: number; grad: number | null; wide?: boolean }) {
  const w = wide ? 96 : 78;
  return (
    <g transform={`translate(${x - w / 2},${y - 26})`}>
      <rect width={w} height={52} rx={12} fill="var(--am-surface)" stroke="var(--am-line-strong)" strokeWidth={1.5} />
      <text x={w / 2} y={15} textAnchor="middle" fontSize={11} fontWeight={700} fill="var(--am-muted)">
        {label}
      </text>
      <text x={w / 2} y={31} textAnchor="middle" fontSize={12.5} fontWeight={700} fill={C.blue} className="tabular">
        {fmt(value, 3)}
      </text>
      {grad !== null && (
        <text x={w / 2} y={46} textAnchor="middle" fontSize={11} fontWeight={700} fill={C.orange} className="tabular">
          ∂L = {fmt(grad, 3)}
        </text>
      )}
    </g>
  );
}

export function BackpropLab(props: WidgetProps) {
  const [x1, setX1] = useState(1);
  const [x2, setX2] = useState(-0.5);
  const [w, setW] = useState({ w1: 0.4, w2: -0.6, b: 0.1 });
  const [target, setTarget] = useState(1);
  const [lr, setLr] = useState(1);
  const [losses, setLosses] = useState<number[]>([]);
  const t = neuronTrace(x1, x2, w.w1, w.w2, w.b, target);
  const step = () => {
    setLosses((l) => [...l, t.loss].slice(-60));
    setW({ w1: w.w1 - lr * t.dLdw1, w2: w.w2 - lr * t.dLdw2, b: w.b - lr * t.dLdb });
  };
  const W = 640;
  const H = 260;
  const edges: Array<[number, number, number, number]> = [
    [60, 50, 200, 85],
    [60, 120, 200, 85],
    [60, 160, 200, 175],
    [60, 230, 200, 175],
    [200, 85, 330, 130],
    [200, 175, 330, 130],
    [60, 130, 330, 130],
    [330, 130, 450, 130],
    [450, 130, 575, 130],
  ];

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Prediction a = σ(z)" value={fmt(t.a, 3)} />
          <Stat label="Loss (a − y)²" value={fmt(t.loss, 4)} tone="brand" />
          <Stat label="∂L/∂w₁" value={fmt(t.dLdw1, 4)} />
          <Stat label="Steps taken" value={losses.length} />
        </>
      }
      controls={
        <>
          <Slider label="Input x₁" value={x1} min={-2} max={2} step={0.1} onChange={setX1} format={(v) => fmt(v, 1)} />
          <Slider label="Input x₂" value={x2} min={-2} max={2} step={0.1} onChange={setX2} format={(v) => fmt(v, 1)} />
          <Slider label="Weight w₁" value={w.w1} min={-3} max={3} step={0.01} onChange={(v) => setW({ ...w, w1: v })} format={(v) => fmt(v, 2)} />
          <Slider label="Weight w₂" value={w.w2} min={-3} max={3} step={0.01} onChange={(v) => setW({ ...w, w2: v })} format={(v) => fmt(v, 2)} />
          <Slider label="Bias b" value={w.b} min={-3} max={3} step={0.01} onChange={(v) => setW({ ...w, b: v })} format={(v) => fmt(v, 2)} />
          <Toggle checked={target === 1} onChange={(v) => setTarget(v ? 1 : 0)} label={`Target y = ${target}`} />
          <Slider label="Learning rate η" value={lr} min={0.1} max={5} step={0.1} onChange={setLr} format={(v) => fmt(v, 1)} />
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={step}>
            Take a gradient step
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setLosses([])}>
            Clear history
          </Button>
        </>
      }
    >
      <ChartCard title="Forward values (blue) flow right; gradients (orange) flow back">
        <div className="overflow-x-auto">
          <svg viewBox={`0 0 ${W} ${H}`} className="block w-full min-w-[560px]" role="img" aria-label="Computation graph of one neuron">
            {edges.map(([a, b, c, d], i) => (
              <line key={i} x1={a} y1={b} x2={c} y2={d} stroke="var(--am-line-strong)" strokeWidth={1.5} />
            ))}
            <GraphNode x={60} y={50} label="x₁" value={x1} grad={null} />
            <GraphNode x={60} y={120} label="w₁" value={w.w1} grad={t.dLdw1} />
            <GraphNode x={60} y={160 + 5} label="x₂" value={x2} grad={null} />
            <GraphNode x={60} y={230} label="w₂" value={w.w2} grad={t.dLdw2} />
            <GraphNode x={200} y={85} label="w₁·x₁" value={w.w1 * x1} grad={t.dLdz} />
            <GraphNode x={200} y={175} label="w₂·x₂" value={w.w2 * x2} grad={t.dLdz} />
            <GraphNode x={330} y={130} label="z = Σ + b" value={t.z} grad={t.dLdz} wide />
            <GraphNode x={450} y={130} label="a = σ(z)" value={t.a} grad={t.dLda} />
            <GraphNode x={575} y={130} label="L = (a − y)²" value={t.loss} grad={1} wide />
          </svg>
        </div>
      </ChartCard>
      {losses.length > 1 && (
        <ChartCard title="Loss after each step">
          <Plot height={130} xDomain={[0, losses.length - 1]} yDomain={[0, Math.max(...losses) * 1.05]} xLabel="Step">
            {(s) => <Line s={s} xs={losses.map((_, i) => i)} ys={losses} color={C.orange} />}
          </Plot>
        </ChartCard>
      )}
      <Note>The chain rule, one node at a time: ∂L/∂a = 2(a − y), then ∂L/∂z = ∂L/∂a · σ(z)(1 − σ(z)), then ∂L/∂w₁ = ∂L/∂z · x₁. An addition copies the gradient to its inputs; a multiplication sends each input the gradient times the other input. Autograd libraries do exactly this, for millions of nodes.</Note>
    </LabFrame>
  );
}

/* ------------------------- Vanishing & exploding signals --------------------- */

export function DeepSignalsLab(props: WidgetProps) {
  const [depth, setDepth] = useState(num(props, 'depth', 15));
  const [act, setAct] = useState<Act>(str(props, 'activation', 'sigmoid'));
  const [init, setInit] = useState<Init>(str(props, 'init', 'xavier'));
  const [seed, reroll] = useSeed();
  const stats = useMemo(() => {
    const rng = new Random(seed);
    return deepStats(depth, 48, act, init, rng, 12);
  }, [depth, act, init, seed]);
  const g = stats.gradNorm;
  const ratio = g[0] / g[g.length - 1];
  const verdict = ratio < 1e-3 ? 'Vanishing' : ratio > 1e3 ? 'Exploding' : 'Healthy';
  const logG = g.map((v) => Math.log10(Math.max(v, 1e-30)));

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Gradient: first ÷ last layer" value={ratio < 1e-3 || ratio > 1e3 ? `10^${fmt(Math.log10(ratio), 1)}` : fmt(ratio, 3)} tone={verdict === 'Healthy' ? 'good' : 'bad'} />
          <Stat label="Verdict" value={verdict} tone={verdict === 'Healthy' ? 'good' : 'bad'} />
          <Stat label="Activation spread, last layer" value={fmt(stats.actStd[stats.actStd.length - 1], 3)} />
          <Stat label="Layers" value={depth} />
        </>
      }
      controls={
        <>
          <Slider label="Depth (layers)" value={depth} min={2} max={40} onChange={setDepth} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Activation</div>
            <Segmented size="sm" value={act} onChange={setAct} options={[{ value: 'sigmoid', label: 'sigmoid' }, { value: 'tanh', label: 'tanh' }, { value: 'relu', label: 'ReLU' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Weight initialisation</div>
            <Segmented size="sm" value={init} onChange={setInit} options={[{ value: 'small', label: 'Tiny (0.01)' }, { value: 'xavier', label: 'Xavier/Glorot' }, { value: 'he', label: 'He/Kaiming' }]} />
          </div>
        </>
      }
      actions={<RerollButton onClick={reroll} label="New random weights" />}
    >
      <ChartCard title="Gradient size at each layer (log₁₀ of the weight-gradient norm)">
        <Plot height={props.compact ? 200 : 230} xDomain={[0.5, depth + 0.5]} yDomain={[Math.min(...logG) - 0.5, Math.max(...logG) + 0.5]} xLabel="Layer (1 = closest to the input)" yFormat={(v) => `1e${fmt(v, 0)}`}>
          {(s) => (
            <>
              <Line s={s} xs={logG.map((_, i) => i + 1)} ys={logG} color={C.orange} />
              <Dots s={s} points={logG.map((v, i) => [i + 1, v] as [number, number])} color={C.orange} r={3} />
            </>
          )}
        </Plot>
      </ChartCard>
      <ChartCard title="Spread (standard deviation) of activations at each layer">
        <Plot height={160} xDomain={[0.5, depth + 0.5]} yDomain={[0, Math.max(0.05, ...stats.actStd) * 1.1]} xLabel="Layer">
          {(s) => <Bars s={s} bars={stats.actStd.map((v, i) => ({ x0: i + 0.6, x1: i + 1.4, y: v }))} color={C.blue} />}
        </Plot>
      </ChartCard>
      <Note>Backprop multiplies one factor per layer. Sigmoid's derivative is at most ¼, so in deep sigmoid nets the early layers barely learn: vanishing gradients. Initialise too small and signals die out; too large and they explode. He initialisation with ReLU (and normalisation layers and residual connections) keeps the signal steady through many layers.</Note>
    </LabFrame>
  );
}

/* -------------------------------- Optimiser race ----------------------------- */

const RACE_LR: Record<SurfaceId, Record<Optimizer, number>> = {
  bowl: { sgd: 0.1, momentum: 0.02, rmsprop: 0.02, adam: 0.05 },
  valley: { sgd: 0.45, momentum: 0.05, rmsprop: 0.05, adam: 0.1 },
  rosenbrock: { sgd: 0.02, momentum: 0.003, rmsprop: 0.01, adam: 0.05 },
  saddle: { sgd: 0.05, momentum: 0.01, rmsprop: 0.02, adam: 0.05 },
  bumpy: { sgd: 0.05, momentum: 0.01, rmsprop: 0.03, adam: 0.05 },
};
const RACERS: Optimizer[] = ['sgd', 'momentum', 'rmsprop', 'adam'];

export function OptimizerRace(props: WidgetProps) {
  const [surface, setSurface] = useState<SurfaceId>(str(props, 'surface', 'valley'));
  const [mult, setMult] = useState(1);
  const [steps, setSteps] = useState(150);
  const [noise, setNoise] = useState(false);
  const [shown, setShown] = useState<Record<Optimizer, boolean>>({ sgd: true, momentum: true, rmsprop: true, adam: true });
  const sf = SURFACES[surface];
  const shade = useMemo(() => {
    const vals: number[] = [];
    for (let i = 0; i <= 24; i++) for (let j = 0; j <= 24; j++) vals.push(sf.f(sf.xDomain[0] + ((sf.xDomain[1] - sf.xDomain[0]) * i) / 24, sf.yDomain[0] + ((sf.yDomain[1] - sf.yDomain[0]) * j) / 24));
    const lo = Math.min(...vals);
    const hi = Math.max(...vals);
    return (x: number, y: number) => Math.log1p(sf.f(x, y) - lo) / Math.log1p(hi - lo);
  }, [sf]);
  const paths = useMemo(() => RACERS.map((o, k) => optimize(sf, sf.start, o, RACE_LR[surface][o] * mult, steps, noise ? { noise: 0.6, rng: new Random(k + 1) } : {})), [sf, surface, mult, steps, noise]);
  const clip = (p: [number, number]) => [Math.max(sf.xDomain[0] - 1, Math.min(sf.xDomain[1] + 1, p[0])), Math.max(sf.yDomain[0] - 1, Math.min(sf.yDomain[1] + 1, p[1]))] as [number, number];
  const finalLoss = paths.map((p) => sf.f(...p[p.length - 1]));
  const minF = sf.f(...sf.minimum);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          {RACERS.map((o, k) => (
            <Stat key={o} label={`${OPTIMIZER_LABELS[o]} final loss`} value={paths[k].length < steps + 1 ? 'diverged' : fmt(finalLoss[k] - minF, 4)} tone={k === finalLoss.indexOf(Math.min(...finalLoss)) ? 'good' : undefined} />
          ))}
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Loss surface</div>
            <Segmented size="sm" value={surface} onChange={setSurface} options={(['valley', 'rosenbrock', 'saddle', 'bumpy', 'bowl'] as SurfaceId[]).map((id) => ({ value: id, label: SURFACES[id].label }))} />
          </div>
          <Slider label="Learning-rate multiplier" value={mult} min={0.1} max={3} step={0.05} onChange={setMult} format={(v) => `${fmt(v, 2)}×`} />
          <Slider label="Steps" value={steps} min={10} max={600} step={10} onChange={setSteps} />
          <Toggle checked={noise} onChange={setNoise} label="Noisy gradients (like mini-batches)" />
          <div className="space-y-1.5">
            {RACERS.map((o, k) => (
              <label key={o} className="flex items-center gap-2 text-sm text-ink-soft">
                <input type="checkbox" checked={shown[o]} onChange={(e) => setShown({ ...shown, [o]: e.target.checked })} />
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: SERIES[k] }} />
                {OPTIMIZER_LABELS[o]} (η = {fmt(RACE_LR[surface][o] * mult, 3)})
              </label>
            ))}
          </div>
        </>
      }
    >
      <ChartCard title="Four optimisers, one start point">
        <Plot height={props.compact ? 280 : 340} xDomain={sf.xDomain} yDomain={sf.yDomain} legend={RACERS.filter((o) => shown[o]).map((o) => ({ label: OPTIMIZER_LABELS[o], color: SERIES[RACERS.indexOf(o)] }))}>
          {(s) => (
            <>
              <FieldMap s={s} value={shade} />
              {RACERS.map((o, k) => (shown[o] ? <Line key={o} s={s} points={paths[k].map(clip)} color={SERIES[k]} width={2} /> : null))}
              <Dots s={s} points={[sf.minimum]} color={C.green} r={5} />
              <Dots s={s} points={[sf.start]} color="var(--am-ink)" r={4.5} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Momentum keeps a running velocity, so it powers through flat stretches and damps zig-zags. RMSProp divides each coordinate by its recent gradient size, so steep and shallow directions get similar step sizes. Adam combines both and is the default for training transformers. Plain gradient descent struggles in the narrow valley and stalls near the saddle.</Note>
    </LabFrame>
  );
}

/* ---------------------------------- Convolution ------------------------------ */

const IMAGES: Record<string, (r: number, c: number) => number> = {
  Digit: (r, c) => {
    const d = Math.abs(Math.hypot(r - 7.5, (c - 7.5) * 1.3) - 5);
    return d < 1.2 ? 1 : 0;
  },
  Square: (r, c) => (r >= 4 && r <= 11 && c >= 4 && c <= 11 ? 1 : 0),
  Cross: (r, c) => (Math.abs(r - 7.5) < 1.5 || Math.abs(c - 7.5) < 1.5 ? 1 : 0),
  Diagonal: (r, c) => (Math.abs(r - c) < 1.5 ? 1 : 0),
};

const KERNELS: Record<string, number[][]> = {
  Identity: [
    [0, 0, 0],
    [0, 1, 0],
    [0, 0, 0],
  ],
  Blur: [
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
    [1 / 9, 1 / 9, 1 / 9],
  ],
  'Vertical edges': [
    [-1, 0, 1],
    [-2, 0, 2],
    [-1, 0, 1],
  ],
  'Horizontal edges': [
    [-1, -2, -1],
    [0, 0, 0],
    [1, 2, 1],
  ],
  Outline: [
    [-1, -1, -1],
    [-1, 8, -1],
    [-1, -1, -1],
  ],
  Sharpen: [
    [0, -1, 0],
    [-1, 5, -1],
    [0, -1, 0],
  ],
};

export function ConvolutionLab(props: WidgetProps) {
  const [image, setImage] = useState<string>(str(props, 'image', 'Digit'));
  const [kernelName, setKernelName] = useState<string>(str(props, 'kernel', 'Vertical edges'));
  const [stride, setStride] = useState(1);
  const [padding, setPadding] = useState(0);
  const [sel, setSel] = useState<[number, number] | null>(null);
  const img = useMemo(() => Array.from({ length: 16 }, (_, r) => Array.from({ length: 16 }, (_, c) => IMAGES[image](r, c))), [image]);
  const kernel = KERNELS[kernelName];
  const out = conv2d(img, kernel, stride, padding);
  const flat = out.flat();
  const lo = Math.min(...flat);
  const hi = Math.max(...flat);
  const norm = out.map((row) => row.map((v) => (hi > lo ? (v - lo) / (hi - lo) : 0)));
  const outSize = convOut(16, 3, stride, padding);
  const inReceptive = (r: number, c: number) => (sel ? r >= sel[0] * stride - padding && r < sel[0] * stride - padding + 3 && c >= sel[1] * stride - padding && c < sel[1] * stride - padding + 3 : false);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Input" value="16 × 16" />
          <Stat label="Output" value={`${outSize} × ${outSize}`} tone="brand" />
          <Stat label="Weights in kernel" value="9 (+1 bias)" />
          <Stat label="Selected output" value={sel ? fmt(out[sel[0]][sel[1]], 2) : 'tap a cell'} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Image</div>
            <Segmented size="sm" value={image} onChange={setImage} options={Object.keys(IMAGES).map((k) => ({ value: k, label: k }))} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Kernel</div>
            <Segmented size="sm" value={kernelName} onChange={setKernelName} options={Object.keys(KERNELS).map((k) => ({ value: k, label: k }))} />
          </div>
          <Slider label="Stride" value={stride} min={1} max={3} onChange={setStride} />
          <Slider label="Padding" value={padding} min={0} max={2} onChange={setPadding} />
        </>
      }
    >
      <div className="grid gap-4 md:grid-cols-[auto_auto_1fr] md:items-start">
        <ChartCard title="Input image">
          <CellGrid values={img} size={props.compact ? 11 : 13} highlight={inReceptive} />
        </ChartCard>
        <ChartCard title="3 × 3 kernel">
          <CellGrid values={kernel.map((r) => r.map((v) => Math.min(1, Math.abs(v) / Math.max(...kernel.flat().map(Math.abs)))))} size={34} label={(r, c) => fmt(kernel[r][c], kernel[r][c] % 1 ? 2 : 0)} color={C.orange} />
        </ChartCard>
        <ChartCard title={`Feature map (${outSize} × ${outSize}): tap a cell to see what it looks at`}>
          <CellGrid values={norm} size={props.compact ? 11 : 13} onCellClick={(r, c) => setSel([r, c])} highlight={(r, c) => !!sel && sel[0] === r && sel[1] === c} color={C.blue} />
        </ChartCard>
      </div>
      <p className={cn('text-xs text-muted')}>Output size = ⌊(16 + 2·padding − 3) / stride⌋ + 1 = {outSize}.</p>
      <Note>A convolution slides one small set of weights over the whole image, so a single 3 × 3 kernel (9 weights) detects its pattern everywhere. Edge kernels light up where brightness changes. A CNN learns hundreds of kernels like these, and stacks them so later layers combine edges into shapes and shapes into objects.</Note>
    </LabFrame>
  );
}
