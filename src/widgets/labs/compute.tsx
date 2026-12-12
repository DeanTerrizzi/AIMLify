import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react';
import { useDeferredValue, useEffect, useMemo, useState } from 'react';
import { Bars, C, Dots, HLine, Label, Legend, Line, Plot, VLine, niceTicks } from '@/components/charts';
import { Button, Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { compact, fmt, pct } from '@/lib/format';
import { useInterval, useMeasure, useSeed } from '@/lib/hooks';
import { bestInterval, trainingStep, type LifeKind, type Schedule } from '@/lib/ml/checkpointing';
import { LINKS, crossoverBytes, formatBytes, formatSeconds, naiveTime, popcount, ringBytesPerGpu, ringLatencyShare, ringStates, ringTime, treeTime, type LinkId, type RingState } from '@/lib/ml/collectives';
import { GEMM_GPU, RIDGE, TILES, bestTile, planGemm, type GemmPlan } from '@/lib/ml/gemm';
import { predictProb, type MLP } from '@/lib/ml/neural';
import { CURVE_LEVELS, accuracy, applyMasks, denseMacs, fineTune, keptShare, packedMacs, prune, pruningTask, type Masks, type PruneMethod, type PruningTask } from '@/lib/ml/pruning';
import { ChartCard, LabFrame, Note, RerollButton, num, type WidgetProps } from '../common';
import { ClassPoints, ProbabilityMap } from './viz';

/* ------------------------------ Checkpointing ------------------------------ */

const LIFE_COLOR: Record<LifeKind, string> = {
  saved: C.blue,
  checkpoint: C.violet,
  recomputed: C.orange,
  transient: C.muted,
};

function Liveness({ sched }: { sched: Schedule }) {
  // Draw at the container's real width, so the text keeps its size on wide screens.
  const [ref, measured] = useMeasure<HTMLDivElement>();
  const L = sched.layers;
  const W = Math.max(300, measured || 320);
  const left = 22;
  const right = 6;
  const top = 18;
  const rowH = Math.min(12, Math.max(5, 260 / (L + 1)));
  const H = top + (L + 1) * rowH + 22;
  const x = (t: number) => left + ((W - left - right) * t) / sched.time;
  const labelEvery = Math.ceil((L + 1) / 9);
  const ticks = niceTicks(0, sched.time, 5).filter((t) => t <= sched.time);
  return (
    <div ref={ref}>
    <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img" aria-label="When each activation is in memory during one training step">
      <rect x={x(L)} y={top - 4} width={x(sched.time) - x(L)} height={(L + 1) * rowH + 8} fill="var(--am-line)" opacity={0.35} />
      <text x={(x(0) + x(L)) / 2} y={11} fontSize={10.5} textAnchor="middle" fill="var(--chart-text)">
        forward →
      </text>
      <text x={(x(L) + x(sched.time)) / 2} y={11} fontSize={10.5} textAnchor="middle" fill="var(--chart-text)">
        ← backward
      </text>
      {Array.from({ length: L + 1 }, (_, i) =>
        i % labelEvery === 0 || i === L ? (
          <text key={i} x={left - 4} y={top + i * rowH + rowH / 2 + 3.5} fontSize={9.5} textAnchor="end" fill="var(--chart-text)">
            {i === 0 ? 'in' : i}
          </text>
        ) : null,
      )}
      {sched.lives.map((l, i) => (
        <rect key={i} x={x(l.from)} y={top + l.index * rowH + 1} width={Math.max(1, x(l.to) - x(l.from))} height={Math.max(2, rowH - 2)} rx={1.5} fill={LIFE_COLOR[l.kind]} opacity={l.kind === 'transient' ? 0.8 : 0.9} />
      ))}
      {ticks.map((t) => (
        <text key={t} x={x(t)} y={H - 6} fontSize={9.5} textAnchor="middle" fill="var(--chart-text)">
          {t}
        </text>
      ))}
    </svg>
    </div>
  );
}

export function CheckpointingLab(props: WidgetProps) {
  const [layers, setLayers] = useState(() => num(props, 'layers', 16));
  const [on, setOn] = useState(false);
  const [everyRaw, setEvery] = useState(4);
  const every = Math.min(everyRaw, layers);

  const none = useMemo(() => trainingStep(layers, null), [layers]);
  const sched = useMemo(() => trainingStep(layers, on ? every : null), [layers, on, every]);
  const best = useMemo(() => bestInterval(layers), [layers]);
  const curve = useMemo(() => Array.from({ length: layers }, (_, i) => trainingStep(layers, i + 1)), [layers]);

  const memPoints = (s: Schedule) => s.ops.flatMap((op, i) => [[op.start, s.memory[i]] as const, [op.end, s.memory[i]] as const]);
  const extra = sched.time / none.time - 1;
  const memoryCurve = curve.map((s, i) => [i + 1, (100 * s.peak) / none.peak] as const);
  const timeCurve = curve.map((s, i) => [i + 1, (100 * s.time) / none.time] as const);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Peak memory" value={sched.peak} sub={`activations; was ${none.peak}`} tone={sched.peak < none.peak ? 'good' : undefined} />
          <Stat label="Extra compute" value={`+${pct(extra, 0)}`} sub={`${sched.recomputed} layers rerun`} tone={extra > 0.3 ? 'bad' : undefined} />
          <Stat label="Checkpoints" value={sched.checkpoints} sub={on ? `every ${every} layers` : 'none'} />
          <Stat label="Best interval" value={best} sub={`√${layers} ≈ ${fmt(Math.sqrt(layers), 1)}`} tone="brand" />
        </>
      }
      controls={
        <>
          <Slider label="Layers" value={layers} min={4} max={32} onChange={setLayers} />
          <Toggle checked={on} onChange={setOn} label="Activation checkpointing" description="Keep only some activations during the forward pass, and recompute the rest when the backward pass needs them." />
          {on && <Slider label="Checkpoint every" value={every} min={1} max={layers} onChange={setEvery} format={(v) => `${v} layer${v === 1 ? '' : 's'}`} hint="Layers per segment. Each segment is recomputed from its first activation." />}
        </>
      }
    >
      <ChartCard title="When each activation is in memory">
        <Legend
          items={[
            { label: 'saved for backward', color: LIFE_COLOR.saved, kind: 'box' },
            { label: 'checkpoint', color: LIFE_COLOR.checkpoint, kind: 'box' },
            { label: 'recomputed', color: LIFE_COLOR.recomputed, kind: 'box' },
            { label: 'freed after use', color: LIFE_COLOR.transient, kind: 'box' },
          ]}
        />
        <Liveness sched={sched} />
        <div className="mt-1 text-xs text-muted">Each row is one layer’s output (“in” is the input batch). Time runs across, in units of one layer’s forward pass; each backward step takes two.</div>
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Activations in memory over the step">
          <Plot
            height={220}
            xDomain={[0, Math.max(sched.time, none.time)]}
            yDomain={[0, none.peak * 1.15]}
            xLabel="time (one layer forward = 1)"
            legend={on ? [{ label: 'with checkpointing', color: C.violet }, { label: 'without', color: C.muted, dashed: true }] : [{ label: 'without checkpointing', color: C.blue }]}
          >
            {(s) => (
              <>
                {on && <Line s={s} points={memPoints(none)} color={C.muted} dashed width={1.5} />}
                <Line s={s} points={memPoints(sched)} color={on ? C.violet : C.blue} />
                <HLine s={s} y={sched.peak} color={on ? C.violet : C.blue} label={`peak ${sched.peak}`} />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title="Memory against compute, by interval">
          <Plot
            height={220}
            xDomain={[1, layers]}
            yDomain={[0, 145]}
            xLabel="checkpoint every … layers"
            yFormat={(v) => `${fmt(v, 0)}%`}
            legend={[
              { label: 'peak memory', color: C.violet },
              { label: 'time per step', color: C.orange },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={100} />
                <Line s={s} points={memoryCurve} color={C.violet} />
                <Line s={s} points={timeCurve} color={C.orange} />
                {on && (
                  <>
                    <VLine s={s} x={every} />
                    <Dots s={s} points={[memoryCurve[every - 1]]} color={C.violet} r={5} />
                    <Dots s={s} points={[timeCurve[every - 1]]} color={C.orange} r={5} />
                  </>
                )}
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        To compute gradients, each layer’s backward pass needs the activation that went into it during the forward pass, and the backward pass runs in reverse order, so the first activations made are the last ones needed. Keeping them all makes memory grow with depth, peaking just as the forward pass ends. Checkpointing keeps only every k-th activation (plus the last segment, whose backward pass comes first). Before each earlier segment’s backward pass, it reruns that segment’s forward pass from its checkpoint. Memory then peaks at about L/k checkpoints plus k recomputed activations, which is smallest when k is near √L, and the price is at most one extra forward pass, about a third more compute per step. Parameters, gradients and optimizer state aren’t counted here; the GPU memory lab adds them up.
      </Note>
    </LabFrame>
  );
}

/* ------------------------------ Tiled matmul ------------------------------ */

const LOG_I: [number, number] = [-1, 3];
const LOG_P: [number, number] = [-2, Math.log10(40)];
const MAX_DRAWN_TILES = 64;

function TileMap({ plan }: { plan: GemmPlan }) {
  const [ref, measured] = useMeasure<HTMLDivElement>();
  const W = Math.max(300, measured || 320);
  const maxH = Math.min(360, Math.max(260, W * 0.62));
  const { M, N, K, tilesM, tilesN } = plan;
  const gap = 8;
  const y0 = 4;
  const u = Math.min((W - 8 - gap) / (K + N), (maxH - 8 - gap) / (K + M));
  const dK = u * K;
  const dN = u * N;
  const dM = Math.max(u * M, 10);
  // Centre the drawing, and make the picture exactly as tall as it needs to be.
  const x0 = (W - (dK + gap + dN)) / 2;
  const H = Math.ceil(2 * y0 + dK + gap + dM);
  const cx = x0 + dK + gap;
  const cy = y0 + dK + gap;
  const drawTiles = tilesM <= MAX_DRAWN_TILES && tilesN <= MAX_DRAWN_TILES;
  const tw = dN / tilesN;
  const th = dM / tilesM;
  const sms = GEMM_GPU.sms;
  const lastWave = plan.waves - 1;
  const partial = plan.tiles % sms !== 0;
  const hr = Math.min(tilesM - 1, 1);
  const hc = Math.min(tilesN - 1, 2);
  const waveColor = (w: number) => (w === lastWave && partial ? C.orange : C.blue);
  const waveOpacity = (w: number) => (w === lastWave && partial ? 0.75 : w % 2 ? 0.55 : 0.32);
  return (
    <div ref={ref}>
      <svg viewBox={`0 0 ${W} ${H}`} className="block h-auto w-full" role="img" aria-label="The tiles of C, coloured by the wave of SMs that computes them">
        <rect x={x0} y={cy} width={dK} height={dM} fill="var(--am-line)" stroke="var(--am-line-strong)" />
        <rect x={cx} y={y0} width={dN} height={dK} fill="var(--am-line)" stroke="var(--am-line-strong)" />
        {drawTiles ? (
          Array.from({ length: tilesM * tilesN }, (_, i) => {
            const r = Math.floor(i / tilesN);
            const c = i % tilesN;
            const w = Math.floor(i / sms);
            return <rect key={i} x={cx + c * tw} y={cy + r * th} width={tw} height={th} fill={waveColor(w)} opacity={waveOpacity(w)} stroke={tw > 4 && th > 4 ? 'var(--am-surface)' : 'none'} strokeWidth={0.6} />;
          })
        ) : (
          <rect x={cx} y={cy} width={dN} height={dM} fill={C.blue} opacity={0.35} />
        )}
        <rect x={x0} y={cy + hr * th} width={dK} height={Math.max(th, 1.5)} fill={C.yellow} opacity={0.85} />
        <rect x={cx + hc * tw} y={y0} width={Math.max(tw, 1.5)} height={dK} fill={C.yellow} opacity={0.85} />
        <rect x={cx + hc * tw} y={cy + hr * th} width={Math.max(tw, 1.5)} height={Math.max(th, 1.5)} fill="none" stroke={C.yellow} strokeWidth={2.5} />
        <text x={x0 + 2} y={cy - 4} fontSize={11} fontWeight={700} fill="var(--chart-text)">
          A ({M} × {K})
        </text>
        <text x={x0 + dK - 2} y={y0 + 12} fontSize={11} fontWeight={700} fill="var(--chart-text)" textAnchor="end">
          B ({K} × {N}) →
        </text>
        <text x={x0 + dK - 2} y={y0 + 28} fontSize={11} fontWeight={700} fill="var(--chart-text)" textAnchor="end">
          C ({M} × {N}) ↘
        </text>
        {!drawTiles && (
          <text x={cx + dN / 2} y={cy + Math.min(dM, 60) / 2 + 4} fontSize={11} textAnchor="middle" fill="var(--chart-text)">
            {compact(plan.tiles)} tiles: too many to draw
          </text>
        )}
      </svg>
    </div>
  );
}

export function TiledMatmulLab(props: WidgetProps) {
  const [sizeExp, setSizeExp] = useState(12);
  const [rowsExp, setRowsExp] = useState(12);
  const [tileIdx, setTileIdx] = useState(() => Math.max(0, TILES.indexOf(num(props, 'tile', 1))));
  const N = 2 ** sizeExp;
  const K = N;
  const M = 2 ** rowsExp;
  const tile = TILES[tileIdx];
  const plan = useMemo(() => planGemm(M, N, K, tile), [M, N, K, tile]);
  const all = useMemo(() => TILES.map((t) => planGemm(M, N, K, t)), [M, N, K]);
  const best = bestTile(M, N, K);
  const peakT = GEMM_GPU.peak / 1e12;

  const roof = Array.from({ length: 201 }, (_, i) => {
    const x = LOG_I[0] + ((LOG_I[1] - LOG_I[0]) * i) / 200;
    return [x, Math.log10(Math.min(GEMM_GPU.peak, GEMM_GPU.bandwidth * 10 ** x) / 1e12)] as const;
  });
  const logPoint = (p: GemmPlan) => [Math.log10(p.intensity), Math.log10(p.achieved / 1e12)] as const;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Speed" value={plan.fits ? `${fmt(plan.achieved / 1e12, 1)} TFLOP/s` : '–'} sub={plan.fits ? `${pct(plan.achieved / GEMM_GPU.peak, 0)} of peak` : 'tile doesn’t fit'} tone={!plan.fits ? 'bad' : plan.achieved > 0.8 * GEMM_GPU.peak ? 'good' : plan.achieved < 0.2 * GEMM_GPU.peak ? 'bad' : undefined} />
          <Stat label="FLOPs per byte" value={fmt(plan.intensity, plan.intensity < 10 ? 2 : 1)} sub={`${plan.bound}-bound`} tone={plan.bound === 'compute' ? 'good' : undefined} />
          <Stat label="Memory traffic" value={`${fmt(plan.bytes / plan.minBytes, plan.bytes / plan.minBytes >= 100 ? 0 : 1)}×`} sub="the minimum" />
          <Stat label="SMs busy" value={pct(plan.busy, 0)} sub={`${compact(plan.tiles)} tiles, ${compact(plan.waves)} wave${plan.waves > 1 ? 's' : ''}`} tone={plan.busy < 0.75 ? 'bad' : undefined} />
        </>
      }
      controls={
        <>
          <Slider label="Matrix size (N = K)" value={sizeExp} min={8} max={13} onChange={setSizeExp} format={(v) => String(2 ** v)} />
          <Slider label="Rows of A (M)" value={rowsExp} min={0} max={13} onChange={setRowsExp} format={(v) => String(2 ** v)} hint="Few rows, as when decoding a few tokens at a time, leave little to reuse." />
          <Slider label="Tile size" value={tileIdx} min={0} max={TILES.length - 1} onChange={setTileIdx} format={(v) => `${TILES[v]} × ${TILES[v]}`} hint="Each block computes one tile of C, and reuses every value it loads once per row or column of its tile." />
          <div className="text-xs text-muted">
            Best tile for this shape: <span className="font-semibold text-ink-soft">{best} × {best}</span>
          </div>
        </>
      }
    >
      <ChartCard title="Which wave of SMs computes each tile of C">
        <Legend
          items={[
            { label: 'full waves', color: C.blue, kind: 'box' },
            { label: 'last, partial wave', color: C.orange, kind: 'box' },
            { label: 'one tile and the panels it reads', color: C.yellow, kind: 'box' },
          ]}
        />
        <TileMap plan={plan} />
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title="Speed by tile size">
          <Plot height={230} xDomain={[0.5, TILES.length + 0.5]} yDomain={[0, 110]} xLabel="tile size" xTickValues={TILES.map((_, i) => i + 1)} xFormat={(v) => String(TILES[Math.round(v) - 1] ?? '')} yFormat={(v) => `${fmt(v, 0)}%`}>
            {(s) => (
              <>
                <Bars s={s} bars={all.map((p, i) => ({ x0: i + 0.6, x1: i + 1.4, y: p.fits ? (100 * p.achieved) / GEMM_GPU.peak : 0 }))} color={(_, i) => (i === tileIdx ? C.violet : C.blue)} opacity={0.9} />
                {all.map((p, i) =>
                  p.fits ? null : (
                    <Label key={i} s={s} x={i + 1} y={8} anchor="middle">
                      too big
                    </Label>
                  ),
                )}
                <HLine s={s} y={100} label="peak" />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title="On the roofline">
          <Plot
            height={230}
            xDomain={LOG_I}
            yDomain={LOG_P}
            xLabel="FLOPs per byte from memory"
            xTickValues={[-1, 0, 1, 2, 3]}
            xFormat={(v) => fmt(10 ** v, v < 0 ? 1 : 0)}
            yFormat={(v) => `${fmt(10 ** v, v < 0 ? 2 : 0)} TF`}
          >
            {(s) => (
              <>
                <Line s={s} points={roof} color={C.muted} width={2.5} />
                <VLine s={s} x={Math.log10(RIDGE)} label="ridge" labelY={s.h - 8} />
                <Dots s={s} points={all.filter((p) => p.fits).map(logPoint)} color={C.blue} r={3.5} />
                {plan.fits && <Dots s={s} points={[logPoint(plan)]} color={C.orange} r={6} />}
                {plan.fits && (
                  <Label s={s} x={logPoint(plan)[0]} y={logPoint(plan)[1]} dx={9} dy={logPoint(plan)[1] > Math.log10(peakT) - 0.35 ? 18 : -6}>
                    {tile} × {tile}
                  </Label>
                )}
                <Label s={s} x={LOG_I[1] - 0.05} y={Math.log10(peakT)} dy={-6} anchor="end">
                  peak {fmt(peakT, 1)} TF
                </Label>
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        A naive kernel computes each element of C on its own, so it fetches a whole row of A and a whole column of B from memory for every output: two loads for every multiply–add, a quarter of a FLOP per byte. A tiled kernel gives each block of threads one tile of C. The block streams the matching panels of A and B through shared memory, and reuses each value it loads for every row or column of its tile, so the traffic falls, and the FLOPs per byte rise, in proportion to the tile size. Past the ridge point, arithmetic rather than memory sets the speed. Tiles can’t grow forever: the tile’s running sums must fit in registers, and fewer, bigger tiles can leave SMs idle in the last wave. The model is an A100-class GPU doing fp32 arithmetic on its ordinary cores; it ignores the L2 cache, which in real kernels absorbs some of the reloads.
      </Note>
    </LabFrame>
  );
}

/* --------------------------------- Pruning --------------------------------- */

const PRUNE_DOMAIN: [number, number] = [-1.25, 1.25];
const METHOD_COLOR: Record<PruneMethod, string> = { magnitude: C.blue, 'two-four': C.orange, neurons: C.violet };
const NO_SCORES: number[] = [];

/** The network drawn as columns of neurons, with every surviving weight as a line weighted by its size. */
function NetworkDiagram({ net, masks, dead, color }: { net: MLP; masks: Masks; dead: boolean[][]; color: string }) {
  const [ref, width] = useMeasure<HTMLDivElement>();
  const w = Math.max(240, width || 320);
  const h = 236;
  const pad = 14;
  const columns = net.sizes.length;
  const x = (l: number) => pad + 8 + (l * (w - 2 * pad - 16)) / (columns - 1);
  const ys = net.sizes.map((n) => {
    const step = n === 1 ? 0 : Math.min(36, (h - 2 * pad) / (n - 1));
    const top = h / 2 - (step * (n - 1)) / 2;
    return Array.from({ length: n }, (_, i) => top + i * step);
  });
  const edges: { x1: number; y1: number; x2: number; y2: number; m: number }[] = [];
  net.W.forEach((W, l) => {
    const nin = net.sizes[l];
    let max = 0;
    W.forEach((v, k) => {
      if (masks[l][k]) max = Math.max(max, Math.abs(v));
    });
    W.forEach((v, k) => {
      if (!masks[l][k]) return;
      const i = Math.floor(k / nin);
      const j = k % nin;
      edges.push({ x1: x(l), y1: ys[l][j], x2: x(l + 1), y2: ys[l + 1][i], m: Math.abs(v) / (max || 1) });
    });
  });
  edges.sort((a, b) => a.m - b.m);
  return (
    <div ref={ref}>
      <svg width={w} height={h} className="block" role="img" aria-label={`${edges.length} connections left`}>
        {edges.map((e, i) => (
          <line key={i} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.y2} stroke={color} strokeOpacity={0.12 + 0.68 * e.m} strokeWidth={0.5 + 2 * e.m} />
        ))}
        {ys.map((column, l) =>
          column.map((y, i) => {
            const end = l === 0 || l === columns - 1;
            const gone = !end && dead[l - 1][i];
            return <circle key={`${l}-${i}`} cx={x(l)} cy={y} r={end ? 6 : 4.5} fill={gone ? 'var(--am-surface)' : C.ink} stroke={gone ? C.muted : 'var(--am-surface)'} strokeWidth={1.5} strokeDasharray={gone ? '2 2' : undefined} />;
          }),
        )}
      </svg>
    </div>
  );
}

export function PruningLab(props: WidgetProps) {
  const [kind, setKind] = useState<'moons' | 'spiral'>('moons');
  const [seed, reroll] = useSeed(3);
  const [method, setMethod] = useState<PruneMethod>('magnitude');
  const [weightsPct, setWeightsPct] = useState(() => num(props, 'removed', 60));
  const [neurons, setNeurons] = useState(8);
  const [showTuned, setShowTuned] = useState(false);

  const task = useMemo(() => pruningTask(kind, seed), [kind, seed]);
  const amount = method === 'magnitude' ? weightsPct / 100 : method === 'neurons' ? neurons / 16 : 0.5;
  const dMethod = useDeferredValue(method);
  const dAmount = useDeferredValue(amount);

  const result = useMemo(() => {
    const p = prune(task.dense, dMethod, dAmount);
    const net = applyMasks(task.dense, p.masks);
    const tunedNet = fineTune(net, task.train, p.masks);
    return { ...p, net, tunedNet, oneShot: accuracy(net, task.test), tuned: accuracy(tunedNet, task.test), kept: keptShare(p.masks) };
  }, [task, dMethod, dAmount]);

  /* One-shot accuracy at every curve setting is cheap; the fine-tuned curve is filled in one setting at a time. */
  const base = useMemo(() => {
    const make = (m: PruneMethod, a: number) => {
      const p = prune(task.dense, m, a);
      const net = applyMasks(task.dense, p.masks);
      return { amount: a, masks: p.masks, net, removed: 1 - keptShare(p.masks), oneShot: accuracy(net, task.test) };
    };
    const magnitude = CURVE_LEVELS.magnitude.map((a) => make('magnitude', a));
    const neuron = CURVE_LEVELS.neurons.map((a) => make('neurons', a));
    return { magnitude, neuron, twoFour: make('two-four', 0.5), jobs: [...magnitude, ...neuron, make('two-four', 0.5)] };
  }, [task]);
  const [tuned, setTuned] = useState<{ task: PruningTask; acc: number[] } | null>(null);
  const tunedAcc = tuned?.task === task ? tuned.acc : NO_SCORES;
  const doneCount = tunedAcc.length;
  useEffect(() => {
    if (!showTuned || doneCount >= base.jobs.length) return;
    const timer = window.setTimeout(
      () => {
        const job = base.jobs[doneCount];
        const value = accuracy(fineTune(job.net, task.train, job.masks), task.test);
        setTuned((prev) => ({ task, acc: [...(prev?.task === task ? prev.acc : []), value] }));
      },
      doneCount === 0 ? 80 : 0,
    );
    return () => window.clearTimeout(timer);
  }, [showTuned, doneCount, base, task]);

  const nMag = base.magnitude.length;
  const curve = (rows: typeof base.magnitude, offset: number) =>
    rows.flatMap((r, i) => {
      const v = showTuned ? tunedAcc[offset + i] : r.oneShot;
      return v === undefined ? [] : [[100 * r.removed, 100 * v] as const];
    });
  const magLine = curve(base.magnitude, 0);
  const neuLine = curve(base.neuron, nMag);
  const twoFourAcc = showTuned ? tunedAcc[nMag + base.neuron.length] : base.twoFour.oneShot;
  const shownAcc = showTuned ? result.tuned : result.oneShot;
  const here = [100 * (1 - result.kept), 100 * shownAcc] as const;
  const allShown = [...magLine, ...neuLine].map((p) => p[1]).concat(here[1]);
  const yMin = Math.min(40, Math.floor(Math.min(...allShown) / 10) * 10);

  const total = task.dense.W.reduce((n, w) => n + w.length, 0);
  const keptCount = Math.round(result.kept * total);
  const dense = task.denseAccuracy;
  const speed = denseMacs(task.dense.sizes) / packedMacs(task.dense.sizes, result.dead);
  const gain = 100 * (result.tuned - result.oneShot);
  const tone = (acc: number) => (acc >= dense - 0.02 ? 'good' : acc < dense - 0.1 ? 'bad' : undefined);
  const color = METHOD_COLOR[dMethod];
  const shown = showTuned ? result.tunedNet : result.net;

  const hist = useMemo(() => {
    const values: { v: number; kept: boolean }[] = [];
    task.dense.W.forEach((w, l) => w.forEach((v, k) => values.push({ v, kept: result.masks[l][k] === 1 })));
    const maxAbs = Math.max(...values.map((d) => Math.abs(d.v))) * 1.02;
    const bins = 41;
    const width = (2 * maxAbs) / bins;
    const kept = new Array<number>(bins).fill(0);
    const gone = new Array<number>(bins).fill(0);
    for (const d of values) {
      const b = Math.min(bins - 1, Math.floor((d.v + maxAbs) / width));
      (d.kept ? kept : gone)[b]++;
    }
    const removedMax = Math.max(0, ...values.filter((d) => !d.kept).map((d) => Math.abs(d.v)));
    return {
      maxAbs,
      total: kept.map((k, b) => ({ x0: -maxAbs + b * width, x1: -maxAbs + (b + 1) * width, y: k + gone[b] })),
      gone: gone.map((g, b) => ({ x0: -maxAbs + b * width, x1: -maxAbs + (b + 1) * width, y: g })),
      top: Math.max(...kept.map((k, b) => k + gone[b])),
      threshold: removedMax,
    };
  }, [task, result.masks]);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Straight after" value={pct(result.oneShot, 0)} sub={`dense was ${pct(dense, 0)}`} tone={tone(result.oneShot)} />
          <Stat label="After fine-tune" value={pct(result.tuned, 0)} sub={`${gain >= 0 ? '+' : '−'}${fmt(Math.abs(gain), 0)} points`} tone={tone(result.tuned)} />
          <Stat label="Weights kept" value={pct(result.kept, 0)} sub={`${keptCount} of ${total}`} />
          {dMethod === 'two-four' ? (
            <Stat label="Speed-up" value="≤2×" sub="on 2:4 tensor cores" tone="brand" />
          ) : (
            <Stat label="Speed-up" value={`${fmt(speed, 1)}×`} sub={dMethod === 'neurons' ? 'smaller matrices' : speed > 1.05 ? 'dead neurons only' : 'zeros still computed'} tone={speed > 1.05 ? 'brand' : undefined} />
          )}
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Task</div>
            <Segmented size="sm" value={kind} onChange={setKind} options={[{ value: 'moons', label: 'Moons' }, { value: 'spiral', label: 'Spiral (harder)' }]} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Remove</div>
            <Segmented size="sm" value={method} onChange={setMethod} options={[{ value: 'magnitude', label: 'Weights' }, { value: 'two-four', label: '2 of every 4' }, { value: 'neurons', label: 'Neurons' }]} />
          </div>
          {method === 'magnitude' && <Slider label="Weights removed" value={weightsPct} min={0} max={98} onChange={setWeightsPct} format={(v) => `${v}%`} hint="The smallest weights in the whole network go first." />}
          {method === 'neurons' && <Slider label="Neurons removed" value={neurons} min={0} max={14} onChange={setNeurons} format={(v) => `${v} of 16 per layer`} hint="The weakest go first, scored by the size of the weights into and out of each one." />}
          {method === 'two-four' && <p className="text-sm text-ink-soft">In every group of four weights going into a neuron, the two smallest go. The first layer has only two inputs, so it stays dense.</p>}
          <Toggle checked={showTuned} onChange={setShowTuned} label="Show after fine-tuning" description="Retrain the surviving weights for 100 steps, holding the removed ones at zero." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New data" />}
    >
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title={showTuned ? 'Predictions after pruning and fine-tuning' : 'Predictions straight after pruning'}>
          <Plot height={props.compact ? 250 : 290} xDomain={PRUNE_DOMAIN} yDomain={PRUNE_DOMAIN}>
            {(s) => (
              <>
                <ProbabilityMap s={s} prob={(x, y) => predictProb(shown, [x, y])} res={props.compact ? 28 : 34} />
                <ClassPoints s={s} data={task.train} r={3} />
                <ClassPoints s={s} data={task.test} r={3} hollow />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">Hollow points are the test set that accuracy is measured on.</div>
        </ChartCard>
        <ChartCard title="What’s left of the network">
          <NetworkDiagram net={shown} masks={result.masks} dead={result.dead} color={color} />
          <div className="mt-1 text-xs text-muted">Two inputs on the left, two hidden layers of 16, one output on the right. Thicker lines are larger weights, relative to their layer. Hollow circles are neurons with nothing left going in or nothing coming out.</div>
        </ChartCard>
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title={showTuned && doneCount < base.jobs.length ? `Accuracy against weights removed (fine-tuning ${doneCount + 1} of ${base.jobs.length}…)` : 'Accuracy against weights removed'}>
          <Plot
            height={230}
            xDomain={[0, 100]}
            yDomain={[yMin, 100]}
            xLabel={showTuned ? 'weights removed, then fine-tuned' : 'weights removed, no fine-tuning'}
            xFormat={(v) => `${fmt(v, 0)}%`}
            yFormat={(v) => `${fmt(v, 0)}%`}
            legend={[
              { label: 'weights', color: METHOD_COLOR.magnitude },
              { label: 'neurons', color: METHOD_COLOR.neurons },
              { label: '2 of 4', color: METHOD_COLOR['two-four'], kind: 'dot' },
            ]}
          >
            {(s) => (
              <>
                <HLine s={s} y={100 * dense} dashed label="dense" />
                <HLine s={s} y={50} />
                <Label s={s} x={0} y={50} dx={4} dy={-5}>
                  coin flip
                </Label>
                <Line s={s} points={magLine} color={METHOD_COLOR.magnitude} />
                <Line s={s} points={neuLine} color={METHOD_COLOR.neurons} />
                {twoFourAcc !== undefined && <Dots s={s} points={[[100 * base.twoFour.removed, 100 * twoFourAcc]]} color={METHOD_COLOR['two-four']} r={5} />}
                <Dots s={s} points={[here]} color={color} r={7} />
              </>
            )}
          </Plot>
          <div className="mt-1 text-xs text-muted">The large dot is the current setting.</div>
        </ChartCard>
        <ChartCard title="Dense weights: kept and removed">
          <Plot
            height={230}
            xDomain={[-hist.maxAbs, hist.maxAbs]}
            yDomain={[0, hist.top * 1.15]}
            xLabel="weight value"
            xFormat={(v) => fmt(v, 1)}
            legend={[
              { label: 'kept', color, kind: 'box' },
              { label: 'removed', color: C.muted, kind: 'box' },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={hist.total} color={color} gap={1} radius={1} />
                <Bars s={s} bars={hist.gone} color={C.muted} gap={1} radius={1} />
                {dMethod === 'magnitude' && hist.threshold > 0 && (
                  <>
                    <VLine s={s} x={-hist.threshold} />
                    <VLine s={s} x={hist.threshold} />
                  </>
                )}
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        Magnitude pruning removes the weights closest to zero, wherever they are. A trained network barely notices at first, then falls off a cliff; retraining the survivors moves the cliff much further out. But a matrix that is 80% zeros takes just as long to multiply on a GPU, unless the zeros follow a pattern the hardware can skip. “2 of every 4” is that pattern on recent NVIDIA tensor cores: it removes half the weights and can make the matrix multiply up to twice as fast. Removing whole neurons shrinks the matrices themselves, so the speed-up is real on any device, but each cut takes large weights out along with small ones. It usually costs more accuracy for the same number of weights removed, especially before fine-tuning; compare the spiral, where the network has less to spare.
      </Note>
    </LabFrame>
  );
}

/* -------------------------------- All-reduce -------------------------------- */

const DRAWN_MAX = 8;
const SIZE_LOG: [number, number] = [3, 9.6];
const TIME_LOG: [number, number] = [-6, 1];
const GPU_LOG: [number, number] = [1, 12];
const ALGO_COLOR = { ring: C.blue, tree: C.green, naive: C.red };

function RingArrow({ cx, y1, y2, color }: { cx: number; y1: number; y2: number; color: string }) {
  return (
    <g>
      <line x1={cx} y1={y1} x2={cx} y2={y2 - 4} stroke={color} strokeWidth={2} />
      <path d={`M${cx - 4},${y2 - 5}L${cx + 4},${y2 - 5}L${cx},${y2}Z`} fill={color} />
    </g>
  );
}

/** Rows are GPUs and columns are chunks; each cell counts the GPUs whose data has been added into it. */
function RingGrid({ n, state }: { n: number; state: RingState }) {
  const [ref, width] = useMeasure<HTMLDivElement>();
  const w = Math.max(260, width || 320);
  const left = 50;
  const top = 18;
  const gap = 12;
  const cellW = Math.min(64, (w - left - 4) / n);
  const cellH = 26;
  const y = (g: number) => top + gap + g * (cellH + gap);
  const h = y(n - 1) + cellH + gap + 2;
  const x = (c: number) => left + c * cellW;
  const full = (1 << n) - 1;
  const color = state.phase === 'all-gather' ? C.green : C.orange;
  const senders = new Set(state.transfers.map((t) => `${t.from}-${t.chunk}`));
  return (
    <div ref={ref}>
      <svg width={w} height={h} className="block" role="img" aria-label={`Ring all-reduce on ${n} GPUs`}>
        <text x={0} y={top - 6} fontSize={11} fill="var(--chart-text)">
          chunk
        </text>
        {Array.from({ length: n }, (_, c) => (
          <text key={c} x={x(c) + cellW / 2} y={top - 6} textAnchor="middle" fontSize={11} fontWeight={600} fill="var(--chart-text)">
            {c}
          </text>
        ))}
        {state.contrib.map((row, g) => (
          <g key={g}>
            <text x={0} y={y(g) + cellH / 2 + 4} fontSize={11} fontWeight={600} fill="var(--chart-text)">
              GPU {g}
            </text>
            {row.map((mask, c) => {
              const k = popcount(mask);
              const done = mask === full;
              return (
                <g key={c}>
                  <rect x={x(c) + 2} y={y(g)} width={cellW - 4} height={cellH} rx={5} fill={done ? C.green : C.blue} fillOpacity={done ? 0.8 : 0.1 + (0.5 * k) / n} stroke={senders.has(`${g}-${c}`) ? color : 'none'} strokeWidth={2} />
                  <text x={x(c) + cellW / 2} y={y(g) + cellH / 2 + 4} textAnchor="middle" fontSize={cellW < 34 ? 10 : 11} fontWeight={600} fill={done ? 'white' : 'var(--chart-text)'}>
                    {done ? '✓' : `${k}/${n}`}
                  </text>
                </g>
              );
            })}
          </g>
        ))}
        {state.transfers.map((t) => {
          const cx = x(t.chunk) + cellW / 2;
          return t.to === t.from + 1 ? (
            <RingArrow key={t.from} cx={cx} y1={y(t.from) + cellH} y2={y(t.to)} color={color} />
          ) : (
            <g key={t.from}>
              <RingArrow cx={cx} y1={y(t.from) + cellH} y2={y(t.from) + cellH + gap} color={color} />
              <RingArrow cx={cx} y1={y(0) - gap} y2={y(0)} color={color} />
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function ringCaption(state: RingState, n: number): string {
  if (state.phase === 'start') return `Each GPU starts with its own gradients, split into ${n} chunks. A cell shows how many GPUs’ data it holds so far.`;
  if (state.phase === 'reduce-scatter') {
    if (state.step === n - 1) return `Reduce-scatter done after ${n - 1} steps: each GPU now holds one chunk summed over all ${n} GPUs (✓). Next, those finished chunks travel round the ring.`;
    return `Reduce-scatter, step ${state.step} of ${n - 1}: every GPU sends one chunk to the next GPU, which adds it to its own copy.`;
  }
  if (state.step === n - 1) return `Done. Every GPU has every chunk, summed over all ${n} GPUs. Each sent ${2 * (n - 1)} chunks of 1/${n} of the data: ${fmt((2 * (n - 1)) / n, 2)}× the message, however many GPUs there are.`;
  return `All-gather, step ${state.step} of ${n - 1}: the finished chunks move on round the ring. Each GPU copies what it receives, with no more adding.`;
}

export function AllReduceLab(props: WidgetProps) {
  const [gpuExp, setGpuExp] = useState(() => Math.round(Math.log2(num(props, 'gpus', 4))));
  const [sizeExp, setSizeExp] = useState(7.4);
  const [linkId, setLinkId] = useState<LinkId>('infiniband');
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);

  const n = 2 ** gpuExp;
  const drawn = Math.min(n, DRAWN_MAX);
  const states = useMemo(() => ringStates(drawn), [drawn]);
  const last = states.length - 1;
  const current = states[Math.min(step, last)];
  useInterval(
    () => {
      if (step >= last) setPlaying(false);
      else setStep(step + 1);
    },
    playing ? 900 : null,
  );

  const link = LINKS[linkId];
  const bytes = 10 ** sizeExp;
  const ring = ringTime(n, bytes, link);
  const tree = treeTime(n, bytes, link);
  const latencyShare = ringLatencyShare(n, bytes, link);
  const cross = crossoverBytes(n, link);
  const best = ring <= tree ? 'ring' : 'tree';
  const logTime = (t: number) => Math.log10(Math.max(t, 1e-9));

  const bySize = useMemo(() => {
    const xs = Array.from({ length: 121 }, (_, i) => SIZE_LOG[0] + ((SIZE_LOG[1] - SIZE_LOG[0]) * i) / 120);
    const line = (f: typeof ringTime) => xs.map((x) => [x, logTime(f(n, 10 ** x, link))] as const);
    return { ring: line(ringTime), tree: line(treeTime), naive: line(naiveTime) };
  }, [n, link]);
  const byGpus = useMemo(() => {
    const xs = Array.from({ length: 111 }, (_, i) => GPU_LOG[0] + ((GPU_LOG[1] - GPU_LOG[0]) * i) / 110);
    const line = (f: typeof ringTime) => xs.map((x) => [x, logTime(f(2 ** x, bytes, link))] as const);
    return { ring: line(ringTime), tree: line(treeTime), naive: line(naiveTime) };
  }, [bytes, link]);
  const legend = [
    { label: 'ring', color: ALGO_COLOR.ring },
    { label: 'tree', color: ALGO_COLOR.tree },
    { label: 'one GPU collects', color: ALGO_COLOR.naive, dashed: true },
  ];
  const crossLog = cross !== null ? Math.log10(cross) : null;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Ring" value={formatSeconds(ring)} sub={`${(2 * (n - 1)).toLocaleString()} steps`} tone={best === 'ring' ? 'good' : undefined} />
          <Stat label="Tree" value={formatSeconds(tree)} sub={`${2 * Math.ceil(Math.log2(n))} hops deep`} tone={best === 'tree' ? 'good' : undefined} />
          <Stat label="Each GPU sends" value={formatBytes(ringBytesPerGpu(n, bytes))} sub={`${fmt((2 * (n - 1)) / n, 2)}× the message`} />
          <Stat label="Ring waits on latency" value={pct(latencyShare, 0)} sub={latencyShare > 0.5 ? 'latency-bound' : 'bandwidth-bound'} tone={latencyShare > 0.5 ? 'bad' : undefined} />
        </>
      }
      controls={
        <>
          <Slider
            label="GPUs"
            value={gpuExp}
            min={GPU_LOG[0]}
            max={GPU_LOG[1]}
            onChange={(v) => {
              setGpuExp(v);
              setStep(0);
              setPlaying(false);
            }}
            format={(v) => (2 ** v).toLocaleString()}
          />
          <Slider label="Message size" value={sizeExp} min={SIZE_LOG[0]} max={SIZE_LOG[1]} step={0.1} onChange={setSizeExp} format={(v) => formatBytes(10 ** v)} hint="Gradients for a 7B model in bf16 are about 14 GB; frameworks send them in buckets of about 25 MB." />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Network</div>
            <Segmented size="sm" value={linkId} onChange={setLinkId} options={(Object.keys(LINKS) as LinkId[]).map((id) => ({ value: id, label: LINKS[id].label }))} />
            <div className="mt-1.5 text-xs text-muted">
              {formatSeconds(link.alpha)} per message, {fmt(link.beta / 1e9, link.beta < 1e11 ? 1 : 0)} GB/s per GPU
            </div>
          </div>
        </>
      }
    >
      <ChartCard title={`Step through a ring all-reduce on ${drawn} GPUs`}>
        <div className="mb-2 flex flex-wrap items-center gap-2">
          <Button variant="secondary" size="sm" onClick={() => setStep(Math.max(0, Math.min(step, last) - 1))} disabled={step === 0} aria-label="Previous step">
            <ChevronLeft className="h-4 w-4" />
          </Button>
          <Button variant="primary" size="sm" onClick={() => (step >= last ? (setStep(0), setPlaying(true)) : setPlaying((p) => !p))}>
            {playing ? <Pause className="h-4 w-4" /> : <Play className="h-4 w-4" />} {playing ? 'Pause' : step >= last ? 'Replay' : 'Play'}
          </Button>
          <Button variant="secondary" size="sm" onClick={() => setStep(Math.min(last, step + 1))} disabled={step >= last} aria-label="Next step">
            <ChevronRight className="h-4 w-4" />
          </Button>
          <Button variant="secondary" size="sm" onClick={() => (setStep(0), setPlaying(false))} aria-label="Back to the start">
            <RotateCcw className="h-4 w-4" />
          </Button>
          <span className="text-sm text-ink-soft">
            Step {Math.min(step, last)} of {last}
          </span>
        </div>
        <RingGrid n={drawn} state={current} />
        <div className="mt-2 text-sm text-ink-soft">{ringCaption(current, drawn)}</div>
        {n > drawn && <div className="mt-1 text-xs text-muted">Showing a ring of {drawn}. With {n.toLocaleString()} GPUs the pattern is the same, in {(2 * (n - 1)).toLocaleString()} steps.</div>}
      </ChartCard>
      <div className="grid gap-4 lg:grid-cols-2">
        <ChartCard title={`Time against message size, ${n.toLocaleString()} GPUs`}>
          <Plot height={230} xDomain={SIZE_LOG} yDomain={TIME_LOG} xLabel="message size" xTickValues={[3, 5, 7, 9]} xFormat={(v) => formatBytes(10 ** v)} yFormat={(v) => formatSeconds(10 ** v)} legend={legend}>
            {(s) => (
              <>
                <Line s={s} points={bySize.naive} color={ALGO_COLOR.naive} dashed />
                <Line s={s} points={bySize.tree} color={ALGO_COLOR.tree} />
                <Line s={s} points={bySize.ring} color={ALGO_COLOR.ring} />
                <VLine s={s} x={sizeExp} />
                {crossLog !== null && crossLog > SIZE_LOG[0] && crossLog < SIZE_LOG[1] && (
                  <>
                    <Dots s={s} points={[[crossLog, logTime(ringTime(n, cross!, link))]]} color={C.ink} r={4} />
                    <Label s={s} x={crossLog} y={logTime(ringTime(n, cross!, link))} dx={crossLog > 7.5 ? -8 : 8} dy={-8} anchor={crossLog > 7.5 ? 'end' : 'start'}>
                      ring wins above {formatBytes(cross!)}
                    </Label>
                  </>
                )}
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title={`Time against cluster size, ${formatBytes(bytes)} message`}>
          <Plot height={230} xDomain={GPU_LOG} yDomain={TIME_LOG} xLabel="GPUs" xTickValues={[1, 3, 5, 7, 9, 11]} xFormat={(v) => (2 ** v).toLocaleString()} yFormat={(v) => formatSeconds(10 ** v)} legend={legend}>
            {(s) => (
              <>
                <Line s={s} points={byGpus.naive} color={ALGO_COLOR.naive} dashed />
                <Line s={s} points={byGpus.tree} color={ALGO_COLOR.tree} />
                <Line s={s} points={byGpus.ring} color={ALGO_COLOR.ring} />
                <VLine s={s} x={gpuExp} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        A ring all-reduce never sends more than its share. In 2(n − 1) steps each GPU passes on one chunk of 1/n of the data, so it sends about twice the message whatever the size of the cluster, which is the least any all-reduce can do. Its weakness is latency: each of those steps pays a fixed start-up cost, so with many GPUs and small messages the ring spends almost all its time waiting. A tree reaches every GPU in about log₂ n hops, which wins for small messages and large clusters; for large messages both are limited by bandwidth. Collecting everything on one GPU is simplest and scales worst, because that GPU’s own link has to carry everyone’s data. Libraries such as NCCL switch algorithms by message size, and training frameworks group small gradients into buckets of tens of megabytes so that each all-reduce runs near full bandwidth. These are idealised costs: real networks add contention, several rings at once, and different speeds inside and between nodes.
      </Note>
    </LabFrame>
  );
}
