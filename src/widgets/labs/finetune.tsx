import { useEffect, useMemo, useRef, useState } from 'react';
import { Bars, C, Dots, HLine, Line, Plot, VLine } from '@/components/charts';
import { Segmented, Slider, Stat } from '@/components/ui';
import { compact, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { energyCaptured, loraParams, lowRank, rankFor, svd } from '@/lib/ml/finetune';
import { Random } from '@/lib/random';
import { useTheme } from '@/lib/theme';
import { ChartCard, LabFrame, Note, RerollButton, type WidgetProps } from '../common';

/* ------------------------------ Matrix heatmap ------------------------------ */

/** Converts any CSS colour string to RGB by painting one pixel. */
function toRgb(color: string): [number, number, number] {
  const c = document.createElement('canvas');
  c.width = c.height = 1;
  const ctx = c.getContext('2d');
  if (!ctx) return [128, 128, 128];
  ctx.fillStyle = '#808080';
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, 1, 1);
  const d = ctx.getImageData(0, 0, 1, 1).data;
  return [d[0], d[1], d[2]];
}

/** A signed matrix drawn one pixel per entry: blue below zero, orange above, faded towards zero. */
function MatrixHeat({ values, scale, label, sub }: { values: number[][]; scale: number; label: string; sub?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const rows = values.length;
  const cols = values[0]?.length ?? 0;
  useEffect(() => {
    // Wait a frame so a theme change has reached the page's colour variables.
    const id = requestAnimationFrame(() => {
      const canvas = ref.current;
      const ctx = canvas?.getContext('2d');
      if (!canvas || !ctx) return;
      const css = getComputedStyle(canvas);
      const neg = toRgb(css.getPropertyValue('--series-1').trim());
      const pos = toRgb(css.getPropertyValue('--series-2').trim());
      const mid = toRgb(css.getPropertyValue('--am-surface-2').trim());
      const img = ctx.createImageData(cols, rows);
      for (let i = 0; i < rows; i++) {
        for (let j = 0; j < cols; j++) {
          const v = values[i][j] / scale;
          const t = Math.min(1, Math.abs(v)) ** 0.75;
          const end = v < 0 ? neg : pos;
          const o = (i * cols + j) * 4;
          img.data[o] = mid[0] + (end[0] - mid[0]) * t;
          img.data[o + 1] = mid[1] + (end[1] - mid[1]) * t;
          img.data[o + 2] = mid[2] + (end[2] - mid[2]) * t;
          img.data[o + 3] = 255;
        }
      }
      ctx.putImageData(img, 0, 0);
    });
    return () => cancelAnimationFrame(id);
  }, [values, scale, rows, cols, theme]);
  return (
    <figure className="min-w-0">
      <canvas ref={ref} width={cols} height={rows} role="img" aria-label={label} className="block aspect-square w-full rounded-md border border-line [image-rendering:pixelated]" />
      <figcaption className="mt-1.5 text-center text-xs font-semibold leading-tight text-ink-soft">{label}</figcaption>
      {sub && <div className="text-center text-[11px] leading-tight text-muted">{sub}</div>}
    </figure>
  );
}

/* ------------------------------ LoRA ------------------------------ */

const D = 64;
const BIG = 4096;
const MAX_K = 32;

type Task = 'style' | 'domain' | 'far';
const TASKS: Record<Task, { label: string; k: number; tail: number }> = {
  style: { label: 'Style tweak', k: 2, tail: 0.1 },
  domain: { label: 'New domain', k: 6, tail: 0.2 },
  far: { label: 'Far from base', k: 32, tail: 0.5 },
};

/** A random smooth vector, so the strong directions show up as broad patterns rather than speckle. */
function smoothVector(r: Random, len: number, width: number): number[] {
  const raw = Array.from({ length: len }, () => r.normal());
  const reach = Math.ceil(3 * width);
  return raw.map((_, i) => {
    let acc = 0;
    let wsum = 0;
    for (let j = Math.max(0, i - reach); j <= Math.min(len - 1, i + reach); j++) {
      const w = Math.exp(-(((i - j) / width) ** 2) / 2);
      acc += w * raw[j];
      wsum += w;
    }
    return acc / wsum;
  });
}

/** `count` smooth directions made exactly perpendicular to each other (Gram–Schmidt). */
function smoothDirections(r: Random, count: number): number[][] {
  const out: number[][] = [];
  for (let tries = 0; out.length < count && tries < 4 * count; tries++) {
    let v = smoothVector(r, D, 2);
    for (let pass = 0; pass < 2; pass++) {
      for (const u of out) {
        const d = u.reduce((acc, x, i) => acc + x * v[i], 0);
        v = v.map((x, i) => x - d * u[i]);
      }
    }
    const norm = Math.hypot(...v);
    if (norm > 1e-3) out.push(v.map((x) => x / norm));
  }
  return out;
}

/**
 * The update full fine-tuning would make to one 64 × 64 matrix: k strong, independent directions whose
 * strength falls off like 1/√j, plus scattered small changes whose total size is `tail` times theirs.
 */
function neededUpdate(seed: number, k: number, tail: number): number[][] {
  const dirs = new Random(seed);
  const U = smoothDirections(dirs, k);
  const V = smoothDirections(dirs, k);
  const signal = Array.from({ length: D }, () => new Array<number>(D).fill(0));
  for (let j = 0; j < Math.min(U.length, V.length); j++) {
    const s = 1 / Math.sqrt(j + 1);
    for (let a = 0; a < D; a++) for (let b = 0; b < D; b++) signal[a][b] += s * U[j][a] * V[j][b];
  }
  const norm = Math.sqrt(signal.flat().reduce((acc, x) => acc + x * x, 0));
  const scatter = new Random(seed + 1);
  const noise = Array.from({ length: D }, () => Array.from({ length: D }, () => scatter.normal()));
  const noiseNorm = Math.sqrt(noise.flat().reduce((acc, x) => acc + x * x, 0));
  return signal.map((row, a) => row.map((x, b) => x / norm + (tail * noise[a][b]) / noiseNorm));
}

export function LoraLab(props: WidgetProps) {
  const [rank, setRank] = useState(8);
  const [k, setK] = useState(TASKS.domain.k);
  const [tail, setTail] = useState(TASKS.domain.tail);
  const [seed, reroll] = useSeed(16);
  const task = (Object.keys(TASKS) as Task[]).find((t) => TASKS[t].k === k && TASKS[t].tail === tail);

  const update = useMemo(() => {
    const W = neededUpdate(seed, k, tail);
    const dec = svd(W);
    const scale = 0.8 * Math.max(...W.flat().map(Math.abs));
    const energy = Array.from({ length: D + 1 }, (_, r) => [r, energyCaptured(dec.S, r)] as [number, number]);
    return { W, dec, scale, energy, need90: rankFor(dec.S, 0.9) };
  }, [seed, k, tail]);

  const approx = useMemo(() => lowRank(update.dec, rank), [update, rank]);
  const missed = useMemo(() => update.W.map((row, i) => row.map((x, j) => x - approx[i][j])), [update, approx]);
  const captured = energyCaptured(update.dec.S, rank);
  const small = loraParams(D, D, rank);
  const big = loraParams(BIG, BIG, rank);
  const sMax = update.dec.S[0] * 1.08;

  const chooseTask = (t: Task) => {
    setK(TASKS[t].k);
    setTail(TASKS[t].tail);
  };

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Energy captured" value={pct(captured, 1)} sub={`by rank ${rank}`} tone="brand" />
          <Stat label="Rank for 90%" value={String(update.need90)} sub={`intrinsic rank ${k}`} />
          <Stat label="Adapter size" value={pct(small / (D * D), 0)} sub="of the full matrix" tone={small > D * D ? 'bad' : undefined} />
          <Stat label="At 4096 × 4096" value={compact(big)} sub={`${pct(big / (BIG * BIG), 2)} of 16.8M`} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-medium text-ink-soft">Task</div>
            <Segmented size="sm" value={task ?? ('custom' as Task)} onChange={chooseTask} options={(Object.keys(TASKS) as Task[]).map((t) => ({ value: t, label: TASKS[t].label }))} />
          </div>
          <Slider label="LoRA rank r" value={rank} min={1} max={D} step={1} onChange={setRank} hint="B is 64 × r and A is r × 64, so BA has rank at most r." />
          <Slider label="Intrinsic rank of the task" value={k} min={1} max={MAX_K} step={1} onChange={setK} hint="How many strong, independent directions the needed update has." />
          <Slider label="Scattered small changes" value={tail} min={0} max={1} step={0.05} onChange={setTail} format={(v) => pct(v, 0)} hint="Weak changes spread over every direction, sized relative to the strong ones." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New update" />}
    >
      <ChartCard title={`The update fine-tuning needs, and the best rank-${rank} LoRA`}>
        <div className="grid grid-cols-3 gap-2 sm:gap-4">
          <MatrixHeat values={update.W} scale={update.scale} label="Needed ΔW" sub="4,096 numbers" />
          <MatrixHeat values={approx} scale={update.scale} label={`Rank-${rank} BA`} sub={`${compact(small)} numbers`} />
          <MatrixHeat values={missed} scale={update.scale} label="Missed" sub={`${pct(1 - captured, 0)} of energy`} />
        </div>
        <div className="mt-3 flex items-center justify-center gap-4 text-[11px] text-muted">
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: C.blue }} />
            negative
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm border border-line bg-surface-2" />
            zero
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: C.orange }} />
            positive
          </span>
        </div>
      </ChartCard>
      <div className="grid gap-4 md:grid-cols-2">
        <ChartCard title="Singular values: the strength of each direction">
          <Plot
            height={props.compact ? 200 : 230}
            xDomain={[0.5, D + 0.5]}
            yDomain={[0, sMax]}
            xLabel="direction"
            xTickValues={[1, 8, 16, 24, 32, 40, 48, 56, 64]}
            yFormat={(v) => v.toFixed(2)}
            legend={[
              { label: `kept (top ${rank})`, color: C.blue, kind: 'box' },
              { label: 'dropped', color: C.muted, kind: 'box' },
            ]}
          >
            {(s) => (
              <>
                <Bars s={s} bars={update.dec.S.map((v, i) => ({ x0: i + 0.6, x1: i + 1.4, y: v }))} color={(_, i) => (i < rank ? C.blue : C.muted)} gap={0} radius={1} />
                <VLine s={s} x={k + 0.5} label={`k = ${k}`} />
              </>
            )}
          </Plot>
        </ChartCard>
        <ChartCard title="Energy captured by rank">
          <Plot height={props.compact ? 200 : 230} xDomain={[0, D]} yDomain={[0, 1]} xLabel="rank r" xTickValues={[0, 8, 16, 24, 32, 40, 48, 56, 64]} yFormat={(v) => pct(v, 0)}>
            {(s) => (
              <>
                <HLine s={s} y={0.9} label="90%" />
                <VLine s={s} x={D / 2} label="as big as the matrix" labelY={s.h - 8} />
                <Line s={s} points={update.energy} color={C.blue} width={2.4} />
                <Dots s={s} points={[[rank, captured]]} color={C.orange} r={5} />
              </>
            )}
          </Plot>
        </ChartCard>
      </div>
      <Note>
        Full fine-tuning would learn every entry of the update on the left. LoRA learns B and A instead, so its update has rank at most r. The middle panel is the best any rank-r adapter could do (keeping the r strongest directions); training gets close to it. When a task needs only a few strong directions, a small rank captures nearly everything and misses only scattered small changes. A task far from what the base model already knows spreads its update over many directions, and that's when a higher rank, or full fine-tuning, pays off. For this small matrix, rank 32 already costs as much as the matrix itself; for a 4096 × 4096 matrix that point is rank 2048.
      </Note>
    </LabFrame>
  );
}
