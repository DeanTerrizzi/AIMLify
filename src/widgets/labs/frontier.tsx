import { Pause, Play, RotateCcw } from 'lucide-react';
import { Fragment, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { Bars, C, Dots, HLine, Line, Plot, type Scales } from '@/components/charts';
import { Button, Segmented, Stat } from '@/components/ui';
import { fmt, pct } from '@/lib/format';
import { useInterval, useMeasure, useSeed } from '@/lib/hooks';
import type { Labeled } from '@/lib/ml/data';
import { MOE_DEFAULTS, createMoE, expertCapacity, imbalance, moePredict, moeStep, moeTask, topExpert, type Balancing, type MoE, type MoEConfig, type StepStats } from '@/lib/ml/moe';
import { FOUND_COSINE, L1_STRENGTHS, SAE_DEFAULTS, createSAE, featureMatch, featuresPerInput, saeStep, sampleToy, type SAE, type SAEConfig, type SAEStats, type SparsityMethod } from '@/lib/ml/sae';
import { DPO_DEFAULTS, createPolicy, dpoTask, optimalPolicy, preferenceStep, rewardAndKL, samplePairs, type DPOConfig, type DPOStats, type Labels, type Policy, type PreferenceLoss } from '@/lib/ml/dpo';
import { DRAFT_MIX, START, WORDS, expectedTokens, makeLanguage, meanAcceptance, speculativeRound, speedup, trustDraftRound, type DraftQuality, type Round } from '@/lib/ml/speculative';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, type WidgetProps } from '../common';
import { ClassPoints, ProbabilityMap } from './viz';

/* ------------------------------ Mixture of experts ------------------------------ */

/** Expert colours, ordered so that small mixtures avoid the blue and orange used for the two classes. */
const EXPERT_COLORS = [C.aqua, C.magenta, C.yellow, C.green, C.violet, C.red, C.blue, C.orange];
const MOE_DOMAIN: [number, number] = [-1.15, 1.15];
const MOE_STEPS = 1000;
const MOE_MORE = 600;
const STEPS_PER_TICK = 8;
const IDLE_SHARE = 0.02;

/** Axis label with a decimal only when the tick needs one, so ticks every 0.5 don't print as 1, 1, 2, 2. */
const tickLabel = (v: number) => fmt(v, Math.abs(v - Math.round(v)) < 1e-9 ? 0 : 1);

type CapacityChoice = 'none' | '2' | '1.25' | '1';

interface MoERun {
  key: string;
  model: MoE;
  step: number;
  limit: number;
  last: StepStats;
  history: { step: number; accuracy: number; busiest: number }[];
}

function configFor(topK: number, balancing: Balancing, capacity: CapacityChoice): MoEConfig {
  return { ...MOE_DEFAULTS, topK, balancing, capacity: capacity === 'none' ? null : Number(capacity) };
}

function newRun(key: string, data: readonly Labeled[], experts: number, seed: number, cfg: MoEConfig): MoERun {
  const model = createMoE(experts, new Random(seed * 7 + 1));
  const last = moeStep(model, data, cfg, false);
  return { key, model, step: 0, limit: MOE_STEPS, last, history: [{ step: 0, accuracy: last.accuracy, busiest: Math.max(...last.loads) }] };
}

/** Shades each region by the expert the router would choose first there. */
function ExpertMap({ s, model, res }: { s: Scales; model: MoE; res: number }) {
  const [x0, x1] = s.xDomain;
  const [y0, y1] = s.yDomain;
  const dx = (x1 - x0) / res;
  const dy = (y1 - y0) / res;
  const cells: ReactNode[] = [];
  for (let i = 0; i < res; i++) {
    for (let j = 0; j < res; j++) {
      const e = topExpert(model, x0 + (i + 0.5) * dx, y0 + (j + 0.5) * dy);
      cells.push(
        <rect
          key={i * res + j}
          x={s.x(x0 + i * dx)}
          y={s.y(y0 + (j + 1) * dy)}
          width={s.x(x0 + dx) - s.x(x0) + 0.6}
          height={s.y(y0) - s.y(y0 + dy) + 0.6}
          fill={EXPERT_COLORS[e]}
          fillOpacity={0.42}
        />,
      );
    }
  }
  return <g shapeRendering="crispEdges">{cells}</g>;
}

export function MoELab(props: WidgetProps) {
  const [kind, setKind] = useState<'moons' | 'spiral'>('moons');
  const [experts, setExperts] = useState(() => num(props, 'experts', 4));
  const [topK, setTopK] = useState(1);
  const [balancing, setBalancing] = useState<Balancing>('none');
  const [capacity, setCapacity] = useState<CapacityChoice>('none');
  const [seed, reroll] = useSeed(1);
  const [restarts, setRestarts] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [, setFrame] = useState(0);

  const data = useMemo(() => moeTask(kind, seed), [kind, seed]);
  const cfg = configFor(topK, balancing, capacity);
  const key = `${kind}|${seed}|${experts}|${topK}|${restarts}`;
  const runRef = useRef<MoERun | null>(null);
  if (!runRef.current || runRef.current.key !== key) runRef.current = newRun(key, data, experts, seed, cfg);
  const run = runRef.current;

  // A new run starts playing straight away.
  useEffect(() => setPlaying(true), [key]);

  useInterval(
    () => {
      const r = runRef.current;
      if (!r) return;
      for (let i = 0; i < STEPS_PER_TICK && r.step < r.limit; i++) {
        r.last = moeStep(r.model, data, cfg);
        r.step += 1;
        if (r.step % 10 === 0) r.history.push({ step: r.step, accuracy: r.last.accuracy, busiest: Math.max(...r.last.loads) });
      }
      if (r.step >= r.limit) {
        r.last = moeStep(r.model, data, cfg, false);
        setPlaying(false);
      }
      setFrame((f) => f + 1);
    },
    playing ? 40 : null,
  );

  /* Changing how the router is balanced, or the capacity, carries on from the current model. */
  const carryOn = () => {
    const r = runRef.current;
    if (r && r.step >= r.limit) r.limit = r.step + MOE_MORE;
    setPlaying(true);
  };

  const stats = run.last;
  const E = run.model.E;
  const k = Math.min(topK, E);
  const loads = stats.loads;
  const idle = loads.filter((l) => l < IDLE_SHARE).length;
  const busiest = imbalance(loads);
  const capShare = cfg.capacity === null ? null : expertCapacity(data.length, k, E, cfg.capacity) / (data.length * k);
  const res = props.compact ? 28 : 34;
  const plotH = props.compact ? 240 : 280;
  const finished = run.step >= run.limit;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Accuracy" value={pct(stats.accuracy, 0)} sub="training points" tone={stats.accuracy >= 0.95 ? 'good' : stats.accuracy < 0.8 ? 'bad' : undefined} />
          <Stat label="Busiest expert" value={`${fmt(busiest, 1)}×`} sub="its even share" tone={busiest > 2 ? 'bad' : busiest < 1.3 ? 'good' : undefined} />
          <Stat label="Idle experts" value={`${idle} of ${E}`} sub="under 2% of tokens" tone={idle > 0 ? 'bad' : 'good'} />
          <Stat label="Tokens dropped" value={cfg.capacity === null ? '–' : pct(stats.dropped, 0)} sub={cfg.capacity === null ? 'no capacity limit' : `capacity ${cfg.capacity}×`} tone={cfg.capacity !== null && stats.dropped > 0.1 ? 'bad' : undefined} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Task</div>
            <Segmented size="sm" value={kind} onChange={setKind} options={[{ value: 'moons', label: 'Moons' }, { value: 'spiral', label: 'Spiral (harder)' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Experts</div>
            <Segmented size="sm" value={String(experts)} onChange={(v) => setExperts(Number(v))} options={[{ value: '2', label: '2' }, { value: '4', label: '4' }, { value: '8', label: '8' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Experts per token</div>
            <Segmented size="sm" value={String(topK)} onChange={(v) => setTopK(Number(v))} options={[{ value: '1', label: 'Top 1' }, { value: '2', label: 'Top 2' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Load balancing</div>
            <Segmented
              size="sm"
              value={balancing}
              onChange={(v) => {
                setBalancing(v);
                carryOn();
              }}
              options={[
                { value: 'none', label: 'None' },
                { value: 'aux', label: 'Extra loss' },
                { value: 'bias', label: 'Bias' },
              ]}
            />
            <p className="mt-1.5 text-xs text-muted">Changes here carry on training the current model.</p>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Capacity per expert</div>
            <Segmented
              size="sm"
              value={capacity}
              onChange={(v) => {
                setCapacity(v);
                carryOn();
              }}
              options={[
                { value: 'none', label: 'No limit' },
                { value: '2', label: '2×' },
                { value: '1.25', label: '1.25×' },
                { value: '1', label: '1×' },
              ]}
            />
          </div>
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => (finished ? setRestarts((r) => r + 1) : setPlaying((p) => !p))}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? 'Pause' : finished ? 'Train again' : 'Play'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setRestarts((r) => r + 1)} aria-label="Start training again">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <RerollButton onClick={reroll} label="New start" />
          <span className="text-sm text-ink-soft">
            Step {run.step.toLocaleString()} of {run.limit.toLocaleString()}
          </span>
        </>
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Which expert takes each point">
          <Plot height={plotH} xDomain={MOE_DOMAIN} yDomain={MOE_DOMAIN}>
            {(s) => (
              <>
                <ExpertMap s={s} model={run.model} res={res} />
                {data.map((d, i) => (
                  <circle key={i} cx={s.x(d.x)} cy={s.y(d.y)} r={1.7} fill="var(--am-ink)" opacity={0.5} />
                ))}
              </>
            )}
          </Plot>
          <div className="mt-2 flex flex-wrap gap-x-3 gap-y-1 text-xs text-ink-soft">
            {loads.map((l, e) => (
              <span key={e} className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: EXPERT_COLORS[e] }} />
                Expert {e + 1}: {pct(l, 0)}
              </span>
            ))}
          </div>
        </ChartCard>
        <ChartCard title="Predictions">
          <Plot height={plotH} xDomain={MOE_DOMAIN} yDomain={MOE_DOMAIN}>
            {(s) => (
              <>
                <ProbabilityMap s={s} prob={(x, y) => moePredict(run.model, x, y, k)} res={res} />
                <ClassPoints s={s} data={data} r={2.6} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Share of tokens per expert">
          <Plot
            height={220}
            xDomain={[0.4, E + 0.6]}
            yDomain={[0, 100]}
            xLabel="expert"
            xTickValues={Array.from({ length: E }, (_, e) => e + 1)}
            xFormat={(v) => fmt(v, 0)}
            yFormat={(v) => `${fmt(v, 0)}%`}
          >
            {(s) => (
              <>
                <Bars s={s} bars={loads.map((l, e) => ({ x0: e + 0.6, x1: e + 1.4, y: 100 * l }))} color={(_, i) => EXPERT_COLORS[i]} />
                <HLine s={s} y={100 / E} label="even" />
                {capShare !== null && <HLine s={s} y={100 * capShare} color={C.red} label="capacity" />}
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">Tokens above an expert’s capacity are dropped: they skip the expert and add nothing to the output.</div>
        </ChartCard>
        <ChartCard title="During training">
          <Plot
            height={220}
            xDomain={[0, run.limit]}
            yDomain={[0, 100]}
            xLabel="training step"
            yFormat={(v) => `${fmt(v, 0)}%`}
            legend={[
              { label: 'accuracy', color: C.green },
              { label: 'busiest expert’s share', color: C.red },
              { label: 'even share', color: C.muted, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={100 / E} />
                <Line s={s} points={run.history.map((h) => [h.step, 100 * h.accuracy] as const)} color={C.green} />
                <Line s={s} points={run.history.map((h) => [h.step, 100 * h.busiest] as const)} color={C.red} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        A toy model: the experts are tiny networks on 2-D points rather than MLPs on tokens, and every step trains on all 300 points. Each chosen expert’s output is weighted by the router’s softmax probability, as in the Switch Transformer. The extra loss is Switch’s load-balancing loss. The bias method adds a bias to each expert’s routing score, used only to choose experts, and moves it a little each step towards an even load, as in DeepSeek-V3.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Sparse autoencoder ------------------------------ */

const SAE_STEPS = 1500;
const SAE_MORE = 800;
const SAE_PER_TICK = 15;
const SAE_POINTS = 400;
const SAE_HALF = 1.7;
const SAE_DIRECTION_LENGTH = 1.25;

type Strength = keyof typeof L1_STRENGTHS;
type Frequency = '0.05' | '0.15' | '0.4';

interface SAERun {
  key: string;
  sae: SAE;
  step: number;
  limit: number;
  last: SAEStats;
  found: number;
  history: { step: number; explained: number; found: number }[];
}

const latentColor = (j: number) => EXPERT_COLORS[j % EXPERT_COLORS.length];

function countFound(sae: SAE, features: [number, number][], stats: SAEStats): number {
  return featureMatch(sae, features, stats.freq).filter((c) => c > FOUND_COSINE).length;
}

/** An arrow from the origin along a direction, in data coordinates. */
function Arrow({ s, dx, dy, color, dashed }: { s: Scales; dx: number; dy: number; color: string; dashed?: boolean }) {
  const x0 = s.x(0);
  const y0 = s.y(0);
  const x1 = s.x(dx);
  const y1 = s.y(dy);
  const len = Math.hypot(x1 - x0, y1 - y0) || 1;
  const ux = (x1 - x0) / len;
  const uy = (y1 - y0) / len;
  const head = 9;
  const wing = 4.5;
  const bx = x1 - ux * head;
  const by = y1 - uy * head;
  return (
    <g>
      <line x1={x0} y1={y0} x2={bx} y2={by} stroke={color} strokeWidth={2.4} strokeLinecap="round" strokeDasharray={dashed ? '4 4' : undefined} />
      <polygon points={`${x1},${y1} ${bx - uy * wing},${by + ux * wing} ${bx + uy * wing},${by - ux * wing}`} fill={color} />
    </g>
  );
}

export function SAELab(props: WidgetProps) {
  const [featureCount, setFeatureCount] = useState(() => num(props, 'features', 5));
  const [frequency, setFrequency] = useState<Frequency>('0.05');
  const [latents, setLatents] = useState(() => num(props, 'latents', 8));
  const [method, setMethod] = useState<SparsityMethod>('l1');
  const [strength, setStrength] = useState<Strength>('medium');
  // Seed 2 shows the typical outcome; about one start in five leaves a feature unfound.
  const [seed, reroll] = useSeed(2);
  const [restarts, setRestarts] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [, setFrame] = useState(0);

  const data = useMemo(() => sampleToy(featureCount, SAE_POINTS, Number(frequency), new Random(seed * 11 + featureCount)), [featureCount, frequency, seed]);
  const perInput = useMemo(() => featuresPerInput(data), [data]);
  const cfg: SAEConfig = { method, l1: L1_STRENGTHS[strength], k: 1, lr: SAE_DEFAULTS.lr };
  const key = `${featureCount}|${frequency}|${latents}|${seed}|${restarts}`;
  const runRef = useRef<SAERun | null>(null);
  if (!runRef.current || runRef.current.key !== key) {
    const sae = createSAE(latents, new Random(seed));
    const last = saeStep(sae, data, cfg, false);
    const found = countFound(sae, data.features, last);
    runRef.current = { key, sae, step: 0, limit: SAE_STEPS, last, found, history: [{ step: 0, explained: last.explained, found: found / featureCount }] };
  }
  const run = runRef.current;

  useEffect(() => setPlaying(true), [key]);

  useInterval(
    () => {
      const r = runRef.current;
      if (!r) return;
      for (let i = 0; i < SAE_PER_TICK && r.step < r.limit; i++) {
        r.last = saeStep(r.sae, data, cfg);
        r.step += 1;
        if (r.step % 15 === 0) {
          r.found = countFound(r.sae, data.features, r.last);
          r.history.push({ step: r.step, explained: r.last.explained, found: r.found / featureCount });
        }
      }
      if (r.step >= r.limit) {
        r.last = saeStep(r.sae, data, cfg, false);
        r.found = countFound(r.sae, data.features, r.last);
        setPlaying(false);
      }
      setFrame((f) => f + 1);
    },
    playing ? 40 : null,
  );

  /* Changing the sparsity method or strength carries on from the current SAE. */
  const carryOn = () => {
    const r = runRef.current;
    if (r && r.step >= r.limit) r.limit = r.step + SAE_MORE;
    setPlaying(true);
  };

  const { sae, last: stats } = run;
  const dead = stats.freq.filter((f) => f === 0).length;
  const finished = run.step >= run.limit;
  const plotH = props.compact ? 260 : 300;
  const featureShare = perInput / featureCount;
  // Keep one unit the same length on both axes, so that angles between directions look right.
  const [boxRef, boxWidth] = useMeasure<HTMLDivElement>();
  const innerW = Math.max(10, boxWidth - 56);
  const innerH = plotH - 36;
  const xHalf = innerW >= innerH ? (SAE_HALF * innerW) / innerH : SAE_HALF;
  const yHalf = innerW >= innerH ? SAE_HALF : (SAE_HALF * innerH) / innerW;
  const busiest = Math.max(...stats.freq);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Variance explained" value={pct(stats.explained, 0)} sub="by the reconstructions" tone={stats.explained >= 0.9 ? 'good' : stats.explained < 0.75 ? 'bad' : undefined} />
          <Stat label="Features found" value={`${run.found} of ${featureCount}`} sub="a latent within 18°" tone={run.found === featureCount ? 'good' : run.found <= featureCount / 2 ? 'bad' : undefined} />
          <Stat label="Active latents" value={fmt(stats.l0, 1)} sub="per input, on average" tone={stats.l0 <= 1.5 ? 'good' : stats.l0 > 2.5 ? 'bad' : undefined} />
          <Stat label="Dead latents" value={`${dead} of ${latents}`} sub="never fire" tone={dead > latents / 2 ? 'bad' : undefined} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">True features</div>
            <Segmented size="sm" value={String(featureCount)} onChange={(v) => setFeatureCount(Number(v))} options={[{ value: '3', label: '3' }, { value: '5', label: '5' }, { value: '8', label: '8' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">How often each feature appears</div>
            <Segmented size="sm" value={frequency} onChange={setFrequency} options={[{ value: '0.05', label: 'Rarely' }, { value: '0.15', label: 'Sometimes' }, { value: '0.4', label: 'Often' }]} />
            <p className="mt-1.5 text-xs text-muted">Inputs hold {fmt(perInput, 1)} features on average.</p>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Latents in the SAE</div>
            <Segmented size="sm" value={String(latents)} onChange={(v) => setLatents(Number(v))} options={[{ value: '3', label: '3' }, { value: '5', label: '5' }, { value: '8', label: '8' }, { value: '16', label: '16' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Sparsity</div>
            <Segmented
              size="sm"
              value={method}
              onChange={(v) => {
                // Under Top-1, a latent that stops winning never trains again, so switching to or from it
                // mid-run strands dead latents. Those switches start afresh; the others carry on.
                const restart = v === 'topk' || method === 'topk';
                setMethod(v);
                if (restart) setRestarts((r) => r + 1);
                else carryOn();
              }}
              options={[
                { value: 'none', label: 'None' },
                { value: 'l1', label: 'L1 penalty' },
                { value: 'topk', label: 'Top-1' },
              ]}
            />
            <p className="mt-1.5 text-xs text-muted">Switching between None and the L1 penalty carries on training the current SAE. Top-1 starts again.</p>
          </div>
          {method === 'l1' && (
            <div>
              <div className="mb-1.5 text-sm font-semibold text-ink-soft">L1 strength</div>
              <Segmented
                size="sm"
                value={strength}
                onChange={(v) => {
                  setStrength(v);
                  carryOn();
                }}
                options={[
                  { value: 'weak', label: 'Weak' },
                  { value: 'medium', label: 'Medium' },
                  { value: 'strong', label: 'Strong' },
                ]}
              />
            </div>
          )}
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => (finished ? setRestarts((r) => r + 1) : setPlaying((x) => !x))}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? 'Pause' : finished ? 'Train again' : 'Play'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setRestarts((r) => r + 1)} aria-label="Start training again">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <RerollButton onClick={reroll} label="New data" />
          <span className="text-sm text-ink-soft">
            Step {run.step.toLocaleString()} of {run.limit.toLocaleString()}
          </span>
        </>
      }
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Inputs and the SAE’s directions">
          <div ref={boxRef}>
          <Plot
            height={plotH}
            xDomain={[-xHalf, xHalf]}
            yDomain={[-yHalf, yHalf]}
            legend={[
              { label: 'true features', color: C.muted, dashed: true },
              { label: 'latent directions', color: C.aqua },
              { label: 'inputs', color: C.ink, kind: 'dot' },
            ]}
          >
            {(s) => (
              <>
                {data.features.map(([fx, fy], i) => (
                  <line key={`f${i}`} x1={s.x(0)} y1={s.y(0)} x2={s.x(1.6 * fx)} y2={s.y(1.6 * fy)} stroke="var(--am-faint)" strokeWidth={1.5} strokeDasharray="5 5" />
                ))}
                {Array.from({ length: data.n }, (_, i) => (
                  <circle key={i} cx={s.x(data.a[2 * i])} cy={s.y(data.a[2 * i + 1])} r={2.1} fill="var(--am-ink)" opacity={0.45} />
                ))}
                {Array.from({ length: sae.m }, (_, j) =>
                  stats.freq[j] === 0 ? null : <Arrow key={`a${j}`} s={s} dx={SAE_DIRECTION_LENGTH * sae.wd[2 * j]} dy={SAE_DIRECTION_LENGTH * sae.wd[2 * j + 1]} color={latentColor(j)} />,
                )}
              </>
            )}
          </Plot>
          </div>
          <div className="mt-1 text-xs text-muted">
            Each arrow is one live latent’s decoder direction. Inputs with a single feature are rebuilt at {pct(stats.shrinkage, 0)} of their true size{stats.shrinkage < 0.9 ? ': the L1 penalty shrinks them' : ''}.
          </div>
        </ChartCard>
        <ChartCard title="How often each latent fires">
          <Plot
            height={plotH}
            xDomain={[0.4, sae.m + 0.6]}
            yDomain={[0, Math.max(10, Math.ceil(125 * Math.max(busiest, featureShare)))]}
            xLabel="latent"
            xTickValues={Array.from({ length: sae.m }, (_, j) => j + 1)}
            xFormat={(v) => fmt(v, 0)}
            yFormat={(v) => `${fmt(v, 0)}%`}
            legend={[
              { label: 'each latent', color: C.aqua, kind: 'box' },
              { label: 'how often one feature appears', color: C.muted, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={stats.freq.map((f, j) => ({ x0: j + 0.6, x1: j + 1.4, y: 100 * f }))} color={(_, j) => latentColor(j)} />
                <HLine s={s} y={100 * featureShare} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">Share of inputs on which each latent is active. A latent that has learned one feature fires at least as often as that feature appears, and more if it also responds to neighbouring features.</div>
        </ChartCard>
      </div>
      <ChartCard title="During training">
        <Plot
          height={200}
          xDomain={[0, run.limit]}
          yDomain={[0, 100]}
          xLabel="training step"
          yFormat={(v) => `${fmt(v, 0)}%`}
          legend={[
            { label: 'variance explained', color: C.green },
            { label: 'features found', color: C.violet },
          ]}
        >
          {(s) => (
            <>
              <Line s={s} points={run.history.map((h) => [h.step, 100 * Math.max(0, h.explained)] as const)} color={C.green} />
              <Line s={s} points={run.history.map((h) => [h.step, 100 * h.found] as const)} color={C.violet} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>
        A toy version of the real thing. Each dot is a model’s “activation” in just two dimensions, made by adding up a few of the true features, each switched on with the chosen frequency and a random strength. With more features than dimensions they’re in superposition, so no pair of axes can separate them. The SAE learns latent directions with unit length; an input’s reconstruction is the sum of the directions of its active latents, each scaled by how strongly it fires. A feature counts as found when a live latent points within about 18° of it. Under Top-1, a latent that stops winning never trains again, which is why real TopK SAEs add an extra loss to revive dead latents.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------------------------------------------ DPO */

const DPO_STEPS = 1500;
const DPO_PER_TICK = 10;
type BetaChoice = '0.2' | '0.5' | '1';
type PairsChoice = '30' | '300' | '3000';

interface DPORun {
  key: string;
  policy: Policy;
  step: number;
  last: DPOStats;
  history: { step: number; chosen: number; rejected: number; kl: number }[];
}

export function DPOLab(props: WidgetProps) {
  const [loss, setLoss] = useState<PreferenceLoss>('dpo');
  const [labels, setLabels] = useState<Labels>('noisy');
  const [beta, setBeta] = useState<BetaChoice>('0.5');
  const [pairCount, setPairCount] = useState<PairsChoice>('300');
  // Seed 2 gives a typical dataset: with 300 noisy pairs, DPO ends close to the ideal policy.
  const [seed, reroll] = useSeed(2);
  const [restarts, setRestarts] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [, setFrame] = useState(0);

  const b = Number(beta);
  const task = useMemo(() => dpoTask(new Random(seed)), [seed]);
  const pairs = useMemo(() => samplePairs(task, Number(pairCount), labels, new Random(seed * 7 + 1)), [task, pairCount, labels, seed]);
  const ideal = useMemo(() => optimalPolicy(task, b), [task, b]);
  const idealStats = useMemo(() => rewardAndKL(task, ideal), [task, ideal]);
  const refProbs = useMemo(() => task.refLogProbs.map(Math.exp), [task]);
  const cfg: DPOConfig = { loss, beta: b, lr: DPO_DEFAULTS.lr };
  const key = `${loss}|${labels}|${beta}|${pairCount}|${seed}|${restarts}`;
  const runRef = useRef<DPORun | null>(null);
  if (!runRef.current || runRef.current.key !== key) {
    const policy = createPolicy(task);
    const last = preferenceStep(policy, task, pairs, cfg, false);
    runRef.current = { key, policy, step: 0, last, history: [{ step: 0, chosen: 0, rejected: 0, kl: 0 }] };
  }
  const run = runRef.current;

  useEffect(() => setPlaying(true), [key]);

  useInterval(
    () => {
      const r = runRef.current;
      if (!r) return;
      for (let i = 0; i < DPO_PER_TICK && r.step < DPO_STEPS; i++) {
        r.last = preferenceStep(r.policy, task, pairs, cfg);
        r.step += 1;
        if (r.step % 10 === 0) r.history.push({ step: r.step, chosen: r.last.chosenShift, rejected: r.last.rejectedShift, kl: r.last.kl });
      }
      if (r.step >= DPO_STEPS) {
        r.last = preferenceStep(r.policy, task, pairs, cfg, false);
        setPlaying(false);
      }
      setFrame((f) => f + 1);
    },
    playing ? 40 : null,
  );

  const stats = run.last;
  const finished = run.step >= DPO_STEPS;
  const margin = stats.chosenShift - stats.rejectedShift;
  const n = task.rewards.length;
  const plotH = props.compact ? 240 : 280;
  const tallest = Math.max(...refProbs, ...stats.probs, ...ideal);
  const probTop = Math.max(10, Math.ceil((115 * tallest) / 10) * 10);
  const shifts = run.history.flatMap((h) => [h.chosen, h.rejected]);
  const shiftLo = Math.min(-1, ...shifts);
  const shiftHi = Math.max(0.5, ...shifts);
  const shiftPad = 0.08 * (shiftHi - shiftLo);
  const klTop = Math.max(0.5, 1.25 * idealStats.kl, 1.1 * Math.max(...run.history.map((h) => h.kl)));
  const overshoot = stats.kl > idealStats.kl + 0.4;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Expected reward" value={fmt(stats.expectedReward, 2)} sub={`π* gets ${fmt(idealStats.expectedReward, 2)}; max 1.5`} />
          <Stat label="KL from the reference" value={`${fmt(stats.kl, 2)} nats`} sub={`π* sits at ${fmt(idealStats.kl, 2)}`} tone={overshoot ? 'bad' : Math.abs(stats.kl - idealStats.kl) < 0.2 ? 'good' : undefined} />
          <Stat label="Margin" value={`${fmt(margin, 1)} nats`} sub={loss === 'ipo' ? `IPO’s target: ${fmt(1 / (2 * b), 1)}` : 'chosen − rejected'} />
          <Stat label="Ranking" value={pct(stats.rankAccuracy, 0)} sub="pairs in the right order" tone={stats.rankAccuracy >= 0.95 ? 'good' : stats.rankAccuracy < 0.85 ? 'bad' : undefined} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Loss</div>
            <Segmented size="sm" value={loss} onChange={setLoss} options={[{ value: 'dpo', label: 'DPO' }, { value: 'ipo', label: 'IPO' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Labels</div>
            <Segmented size="sm" value={labels} onChange={setLabels} options={[{ value: 'noisy', label: 'Noisy' }, { value: 'deterministic', label: 'Better always wins' }]} />
            <p className="mt-1.5 text-xs text-muted">Noisy labellers prefer the better response with probability σ(r₁ − r₂), as the Bradley–Terry model assumes.</p>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">β</div>
            <Segmented size="sm" value={beta} onChange={setBeta} options={[{ value: '0.2', label: '0.2' }, { value: '0.5', label: '0.5' }, { value: '1', label: '1' }]} />
            <p className="mt-1.5 text-xs text-muted">The ideal policy is π* ∝ π_ref · e^(r/β), so a smaller β moves further from the reference.</p>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Preference pairs</div>
            <Segmented size="sm" value={pairCount} onChange={setPairCount} options={[{ value: '30', label: '30' }, { value: '300', label: '300' }, { value: '3000', label: '3,000' }]} />
          </div>
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => (finished ? setRestarts((r) => r + 1) : setPlaying((x) => !x))}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? 'Pause' : finished ? 'Train again' : 'Play'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setRestarts((r) => r + 1)} aria-label="Start training again">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <RerollButton onClick={reroll} label="New data" />
          <span className="text-sm text-ink-soft">
            Step {run.step.toLocaleString()} of {DPO_STEPS.toLocaleString()}
          </span>
        </>
      }
    >
      <ChartCard title="Probability of each response">
        <Plot
          height={plotH}
          xDomain={[0.4, n + 0.6]}
          yDomain={[0, probTop]}
          xLabel="response, from worst to best"
          xTickValues={Array.from({ length: n }, (_, k) => k + 1)}
          xFormat={(v) => fmt(v, 0)}
          yFormat={(v) => `${fmt(v, 0)}%`}
          legend={[
            { label: 'reference', color: C.muted, kind: 'box' },
            { label: 'policy', color: C.aqua, kind: 'box' },
            { label: 'ideal π*', color: C.yellow },
          ]}
        >
          {(s) => (
            <>
              <Bars s={s} bars={Array.from(refProbs, (p, k) => ({ x0: k + 0.58, x1: k + 1, y: 100 * p }))} color={C.muted} />
              <Bars s={s} bars={Array.from(stats.probs, (p, k) => ({ x0: k + 1, x1: k + 1.42, y: 100 * p }))} color={C.aqua} />
              {Array.from(ideal, (p, k) => (
                <line key={k} x1={s.x(k + 0.55)} x2={s.x(k + 1.45)} y1={s.y(100 * p)} y2={s.y(100 * p)} stroke={C.yellow} strokeWidth={3} strokeLinecap="round" />
              ))}
            </>
          )}
        </Plot>
        <div className="mt-1 text-xs text-muted">True rewards rise evenly from −1.5 for response 1 to +1.5 for response 10. The yellow marks show π*, the best policy for the KL-regularised objective with this β.</div>
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Change in log-probability">
          <Plot
            height={220}
            xDomain={[0, DPO_STEPS]}
            yDomain={[shiftLo - shiftPad, shiftHi + shiftPad]}
            xLabel="training step"
            yFormat={tickLabel}
            legend={[
              { label: 'chosen responses', color: C.green },
              { label: 'rejected responses', color: C.red },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={0} />
                <Line s={s} points={run.history.map((h) => [h.step, h.chosen] as const)} color={C.green} />
                <Line s={s} points={run.history.map((h) => [h.step, h.rejected] as const)} color={C.red} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">Averaged over the training pairs, in nats. The loss only needs the gap between the lines to grow, so the chosen responses can lose probability too.</div>
        </ChartCard>
        <ChartCard title="Distance from the reference">
          <Plot
            height={220}
            xDomain={[0, DPO_STEPS]}
            yDomain={[0, klTop]}
            xLabel="training step"
            yFormat={(v) => fmt(v, 1)}
            legend={[
              { label: 'KL(policy ‖ reference)', color: C.violet },
              { label: 'π*', color: C.yellow, dashed: true },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={idealStats.kl} color={C.yellow} />
                <Line s={s} points={run.history.map((h) => [h.step, h.kl] as const)} color={C.violet} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">With enough noisy pairs, DPO settles near π*. When the labels always agree, it overshoots, whatever β is, and piles onto the best response it has seen.</div>
        </ChartCard>
      </div>
      <Note>
        One prompt with ten possible responses, whose true rewards rise evenly from −1.5 to +1.5. The reference policy ignores them. Preference pairs are drawn from the reference policy, as in an offline dataset, and labelled by simulated annotators. The policy gives each response its own logit and is trained with Adam on the chosen loss. With plenty of noisy pairs, the DPO loss is minimised by π*, the policy RLHF aims for. With few pairs, or labels that always agree, the loss keeps falling as the margins grow, and β no longer holds the policy back. IPO’s squared loss stops at a target margin instead. In a real language model, responses share parameters, so pushing one response down moves others too, which makes falling likelihoods even more common.
      </Note>
    </LabFrame>
  );
}

/* -------------------------------------------------------- speculative decoding */

const SPEC_SHOWN = 6;
const SPEC_HIDDEN_PER_TICK = 150;
const SPEC_TICKS = 120;
const SPEC_MAX_K = 8;
type KChoice = '1' | '2' | '3' | '4' | '6' | '8';
type CostChoice = '0.05' | '0.2' | '0.5';
type ChipKind = 'kept' | 'rejected' | 'replacement' | 'bonus' | 'discarded';
const THE = WORDS.indexOf('the');
/** After “the”, the target only ever picks one of these. */
const AFTER_THE = (['small', 'big', 'cat', 'dog', 'bird', 'fish'] as const).map((w) => WORDS.indexOf(w));

interface SpecRun {
  key: string;
  rng: Random;
  shownPrev: number;
  shown: Round[];
  prev: number;
  naivePrev: number;
  accepted: number;
  decisions: number;
  rounds: number;
  words: number;
  /** Next-word counts after “the”: speculative sampling, and keeping every drafted word. */
  spec: Float64Array;
  naive: Float64Array;
  ticks: number;
}

function countAfterThe(counts: Float64Array, prev: number, words: readonly number[]) {
  let ctx = prev;
  for (const w of words) {
    if (ctx === THE) counts[w] += 1;
    ctx = w;
  }
}

const CHIP_STYLE: Record<ChipKind, string> = {
  kept: 'border-good/40 bg-good/15 text-good-ink',
  rejected: 'border-bad/40 bg-bad/10 text-bad-ink line-through',
  replacement: 'border-warn/60 bg-warn/15 text-ink',
  bonus: 'border-brand/40 bg-brand/15 text-brand-ink',
  discarded: 'border-line text-faint line-through',
};

function Chip({ word, kind }: { word: number; kind: ChipKind }) {
  return <span className={`rounded-md border px-1.5 py-0.5 font-mono text-xs ${CHIP_STYLE[kind]}`}>{WORDS[word]}</span>;
}

function DraftRow({ round }: { round: Round }) {
  return (
    <>
      {round.drafted.map((w, j) =>
        j < round.accepted ? (
          <Chip key={j} word={w} kind="kept" />
        ) : j === round.accepted && round.replacement !== null ? (
          <Fragment key={j}>
            <Chip word={w} kind="rejected" />
            <span className="text-xs text-muted">→</span>
            <Chip word={round.replacement} kind="replacement" />
          </Fragment>
        ) : (
          <Chip key={j} word={w} kind="discarded" />
        ),
      )}
      {round.bonus !== null && (
        <>
          <span className="text-xs text-muted">+</span>
          <Chip word={round.bonus} kind="bonus" />
        </>
      )}
    </>
  );
}

function distanceFromTarget(counts: Float64Array, target: Float64Array): number {
  const total = counts.reduce((a, b) => a + b, 0);
  if (total === 0) return NaN;
  let d = 0;
  for (let i = 0; i < counts.length; i++) d += Math.abs(counts[i] / total - target[i]);
  return d / 2;
}

export function SpeculativeLab(props: WidgetProps) {
  const [quality, setQuality] = useState<DraftQuality>('good');
  const [kChoice, setKChoice] = useState<KChoice>('4');
  const [costChoice, setCostChoice] = useState<CostChoice>('0.05');
  const [seed, reroll] = useSeed(1);
  const [restarts, setRestarts] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [, setFrame] = useState(0);

  const k = Number(kChoice);
  const cost = Number(costChoice);
  const lang = useMemo(() => makeLanguage(DRAFT_MIX[quality], new Random(seed)), [quality, seed]);
  const alpha = useMemo(() => meanAcceptance(lang), [lang]);
  const key = `${quality}|${kChoice}|${seed}|${restarts}`;
  const runRef = useRef<SpecRun | null>(null);
  if (!runRef.current || runRef.current.key !== key) {
    runRef.current = {
      key,
      rng: new Random(seed * 31 + restarts),
      shownPrev: START,
      shown: [],
      prev: START,
      naivePrev: START,
      accepted: 0,
      decisions: 0,
      rounds: 0,
      words: 0,
      spec: new Float64Array(WORDS.length),
      naive: new Float64Array(WORDS.length),
      ticks: 0,
    };
  }
  const run = runRef.current;

  useEffect(() => setPlaying(true), [key]);

  useInterval(
    () => {
      const r = runRef.current;
      if (!r) return;
      const shown = speculativeRound(lang, r.shownPrev, k, r.rng);
      r.shown = [shown, ...r.shown].slice(0, SPEC_SHOWN);
      r.shownPrev = shown.emitted[shown.emitted.length - 1];
      for (let i = 0; i < SPEC_HIDDEN_PER_TICK; i++) {
        const round = speculativeRound(lang, r.prev, k, r.rng);
        r.accepted += round.accepted;
        r.decisions += round.accepted + (round.replacement === null ? 0 : 1);
        r.rounds += 1;
        r.words += round.emitted.length;
        countAfterThe(r.spec, r.prev, round.emitted);
        r.prev = round.emitted[round.emitted.length - 1];
        const naive = trustDraftRound(lang, r.naivePrev, k, r.rng);
        countAfterThe(r.naive, r.naivePrev, naive);
        r.naivePrev = naive[naive.length - 1];
      }
      r.ticks += 1;
      if (r.ticks >= SPEC_TICKS) setPlaying(false);
      setFrame((f) => f + 1);
    },
    playing ? 400 : null,
  );

  const finished = run.ticks >= SPEC_TICKS;
  const acceptRate = run.decisions > 0 ? run.accepted / run.decisions : alpha;
  const perPass = run.rounds > 0 ? run.words / run.rounds : expectedTokens(alpha, k);
  const gain = speedup(alpha, k, cost);
  const target = lang.p[THE];
  const specDistance = distanceFromTarget(run.spec, target);
  const naiveDistance = distanceFromTarget(run.naive, target);
  const ks = Array.from({ length: SPEC_MAX_K }, (_, i) => i + 1);
  const yTop = Math.max(2, Math.ceil(expectedTokens(alpha, SPEC_MAX_K) + 0.5));
  const share = (counts: Float64Array) => {
    const total = counts.reduce((a, b) => a + b, 0) || 1;
    const main = AFTER_THE.map((w) => counts[w] / total);
    return [...main, Math.max(0, 1 - main.reduce((a, b) => a + b, 0))];
  };
  const targetShare = [...AFTER_THE.map((w) => target[w]), 0];
  const specShare = share(run.spec);
  const naiveShare = share(run.naive);
  const groupLabels = [...AFTER_THE.map((w) => WORDS[w]), 'other'];
  const shareTop = Math.max(10, Math.ceil((115 * Math.max(...targetShare, ...specShare, ...naiveShare)) / 10) * 10);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Acceptance rate" value={pct(acceptRate, 0)} sub={`expected ${pct(alpha, 0)}`} tone={acceptRate >= 0.75 ? 'good' : acceptRate < 0.55 ? 'bad' : undefined} />
          <Stat label="Words per target pass" value={fmt(perPass, 2)} sub={`formula: ${fmt(expectedTokens(alpha, k), 2)}`} />
          <Stat label="Speed-up" value={`${fmt(gain, 2)}×`} sub={`${pct(cost, 0)} per draft step`} tone={gain >= 1.5 ? 'good' : gain < 1 ? 'bad' : undefined} />
          <Stat label="Off target by" value={Number.isNaN(specDistance) ? '–' : pct(specDistance, 1)} sub={Number.isNaN(naiveDistance) ? 'after “the”' : `if all kept: ${pct(naiveDistance, 0)}`} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Draft model</div>
            <Segmented size="sm" value={quality} onChange={setQuality} options={[{ value: 'good', label: 'Good' }, { value: 'okay', label: 'Okay' }, { value: 'poor', label: 'Poor' }]} />
            <p className="mt-1.5 text-xs text-muted">How closely the draft’s guesses match the target model’s probabilities.</p>
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Words drafted per round (k)</div>
            <Segmented size="sm" value={kChoice} onChange={setKChoice} options={(['1', '2', '3', '4', '6', '8'] as const).map((v) => ({ value: v, label: v }))} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Cost of one draft step</div>
            <Segmented size="sm" value={costChoice} onChange={setCostChoice} options={[{ value: '0.05', label: '5%' }, { value: '0.2', label: '20%' }, { value: '0.5', label: '50%' }]} />
            <p className="mt-1.5 text-xs text-muted">As a share of one pass of the target model.</p>
          </div>
        </>
      }
      actions={
        <>
          <Button variant="primary" size="sm" onClick={() => (finished ? setRestarts((r) => r + 1) : setPlaying((x) => !x))}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? 'Pause' : finished ? 'Run again' : 'Play'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setRestarts((r) => r + 1)} aria-label="Start again">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <RerollButton onClick={reroll} label="New draft model" />
          <span className="text-sm text-ink-soft">{run.rounds.toLocaleString()} rounds sampled</span>
        </>
      }
    >
      <ChartCard title="Draft, then verify">
        <div className="space-y-2">
          {run.shown.length === 0 && <p className="text-sm text-muted">Press Play to start drafting.</p>}
          {run.shown.map((round, i) => (
            <div key={i} className={`flex flex-wrap items-center gap-1.5 ${i === 0 ? '' : 'opacity-60'}`}>
              <DraftRow round={round} />
              <span className="ml-auto pl-2 text-xs text-muted">
                {round.emitted.length} {round.emitted.length === 1 ? 'word' : 'words'}
              </span>
            </div>
          ))}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-x-3 gap-y-1.5 text-xs text-muted">
          <span className="flex items-center gap-1">
            <Chip word={THE} kind="kept" /> accepted
          </span>
          <span className="flex items-center gap-1">
            <Chip word={THE} kind="rejected" /> rejected
          </span>
          <span className="flex items-center gap-1">
            <Chip word={THE} kind="replacement" /> drawn from what’s left
          </span>
          <span className="flex items-center gap-1">
            <Chip word={THE} kind="bonus" /> free extra word
          </span>
          <span className="flex items-center gap-1">
            <Chip word={THE} kind="discarded" /> thrown away
          </span>
        </div>
        <div className="mt-2 text-xs text-muted">Each row is one round, newest first: the draft model guesses {k} {k === 1 ? 'word' : 'words'}, then one pass of the target model checks them all.</div>
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Gains by draft length">
          <Plot
            height={240}
            xDomain={[0.6, SPEC_MAX_K + 0.4]}
            yDomain={[0, yTop]}
            xLabel="words drafted per round (k)"
            xTickValues={ks}
            xFormat={(v) => fmt(v, 0)}
            yFormat={(v) => `${tickLabel(v)}×`}
            legend={[
              { label: 'words per target pass', color: C.aqua },
              { label: 'speed-up', color: C.yellow },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={1} label="break-even" />
                <Line s={s} points={ks.map((x) => [x, expectedTokens(alpha, x)] as const)} color={C.aqua} />
                <Line s={s} points={ks.map((x) => [x, speedup(alpha, x, cost)] as const)} color={C.yellow} />
                <Dots s={s} points={[[k, perPass]]} color={C.aqua} r={5} />
                <Dots s={s} points={[[k, gain]]} color={C.yellow} r={5} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">Curves use (1 − α<sup>k+1</sup>) / (1 − α), with the speed-up dividing by the cost of k draft steps plus one target pass. The dots are what the simulation measured.</div>
        </ChartCard>
        <ChartCard title="Next word after “the”">
          <Plot
            height={240}
            xDomain={[0.4, groupLabels.length + 0.6]}
            yDomain={[0, shareTop]}
            xTickValues={groupLabels.map((_, i) => i + 1)}
            xFormat={(v) => groupLabels[Math.round(v) - 1] ?? ''}
            yFormat={(v) => `${fmt(v, 0)}%`}
            legend={[
              { label: 'target model', color: C.muted, kind: 'box' },
              { label: 'speculative sampling', color: C.aqua, kind: 'box' },
              { label: 'keeping every draft', color: C.magenta, kind: 'box' },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={targetShare.map((v, i) => ({ x0: i + 0.55, x1: i + 0.85, y: 100 * v }))} color={C.muted} gap={1} />
                <Bars s={s} bars={specShare.map((v, i) => ({ x0: i + 0.85, x1: i + 1.15, y: 100 * v }))} color={C.aqua} gap={1} />
                <Bars s={s} bars={naiveShare.map((v, i) => ({ x0: i + 1.15, x1: i + 1.45, y: 100 * v }))} color={C.magenta} gap={1} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">Speculative sampling matches the target model exactly, however good or bad the draft. Keeping every drafted word would be faster still, but it samples from the draft model instead, including words the target never uses after “the”.</div>
        </ChartCard>
      </div>
      <Note>
        The target model is a tiny bigram language over twelve words, and the draft model mixes its probabilities with random mistakes of its own. Each drafted word is kept with probability min(1, p/q). At the first rejection, a replacement is drawn from the leftover distribution, max(0, p − q) rescaled, and the rest of the draft is thrown away. If all k words survive, the target’s pass yields one more word for free. The speed-up assumes a target pass costs the same however many words it checks, which is roughly true while decoding is limited by memory bandwidth rather than arithmetic.
      </Note>
    </LabFrame>
  );
}
