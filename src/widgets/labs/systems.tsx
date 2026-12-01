import { useMemo, useState } from 'react';
import { Bars, C, Dots, HLine, Line, Plot, SERIES, VLine } from '@/components/charts';
import { Segmented, Slider, Stat, Toggle } from '@/components/ui';
import { compact as compactNum, fmt, pct } from '@/lib/format';
import { useSeed } from '@/lib/hooks';
import { bm25, chunkWords, cosine, terms, tfidf, topEigen } from '@/lib/ml/language';
import {
  BYTES_PER,
  chinchillaLoss,
  computeOptimal,
  GPUS,
  inferenceMemory,
  matmulIntensity,
  MODEL_PRESETS,
  paramCount,
  planParallel,
  quantize,
  ridgePoint,
  roofline,
  simulateBatching,
  trainingMemory,
  type Precision,
} from '@/lib/ml/systems';
import { Random } from '@/lib/random';
import { ChartCard, LabFrame, Note, RerollButton, num, str, type WidgetProps } from '../common';
import { KNOWLEDGE_BASE, RAG_QUESTIONS } from './corpora';

const GB = 1e9;
const gb = (bytes: number) => (bytes / GB >= 100 ? fmt(bytes / GB, 0) : fmt(bytes / GB, 1));

function StackBar({ parts, capacity }: { parts: { label: string; value: number; color: string }[]; capacity: number }) {
  const total = parts.reduce((s, p) => s + p.value, 0);
  const scale = Math.max(total, capacity) * 1.05;
  return (
    <div>
      <div className="relative h-10 overflow-hidden rounded-xl bg-surface-2">
        {(() => {
          let left = 0;
          return parts.map((p) => {
            const w = (p.value / scale) * 100;
            const el = <div key={p.label} className="absolute top-0 h-full" style={{ left: `${left}%`, width: `${w}%`, background: p.color }} title={`${p.label}: ${gb(p.value)} GB`} />;
            left += w;
            return el;
          });
        })()}
        <div className="absolute top-0 h-full border-l-2 border-dashed border-ink" style={{ left: `${(capacity / scale) * 100}%` }} />
      </div>
      <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted">
        {parts.map((p) => (
          <span key={p.label} className="inline-flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: p.color }} /> {p.label}: <b className="text-ink">{gb(p.value)} GB</b>
          </span>
        ))}
        <span className="inline-flex items-center gap-1.5">
          <span className="h-3 border-l-2 border-dashed border-ink" /> GPU memory: <b className="text-ink">{capacity / GB} GB</b>
        </span>
      </div>
    </div>
  );
}

/* -------------------------------- GPU memory -------------------------------- */

export function GpuMemoryLab(props: WidgetProps) {
  const [mode, setMode] = useState<'train' | 'infer'>(str(props, 'mode', 'train'));
  const [model, setModel] = useState(num(props, 'model', 1));
  const [gpu, setGpu] = useState(2);
  const [batch, setBatch] = useState(4);
  const [seqLog, setSeqLog] = useState(11);
  const [recompute, setRecompute] = useState(false);
  const [flash, setFlash] = useState(true);
  const [precision, setPrecision] = useState<Precision>('bf16');
  const m = MODEL_PRESETS[model];
  const g = GPUS[gpu];
  const seq = 2 ** seqLog;
  const P = paramCount(m);
  const cap = g.memGB * GB;
  const train = trainingMemory(m, { batch, seq, optimizer: 'adam', recompute, flash });
  const infer = inferenceMemory(m, { precision, kvPrecision: 'bf16', batch, tokens: seq });
  const parts =
    mode === 'train'
      ? [
          { label: 'Weights (bf16)', value: train.weights, color: SERIES[0] },
          { label: 'Gradients', value: train.grads, color: SERIES[1] },
          { label: 'Adam + fp32 master', value: train.optimizer, color: SERIES[4] },
          { label: 'Activations', value: train.activations, color: SERIES[2] },
        ]
      : [
          { label: `Weights (${precision})`, value: infer.weights, color: SERIES[0] },
          { label: 'KV cache', value: infer.kv, color: SERIES[5] },
        ];
  const total = parts.reduce((s, p) => s + p.value, 0);
  const gpusNeeded = Math.ceil(total / (cap * 0.9));

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Parameters" value={compactNum(P)} />
          <Stat label="Total memory" value={`${gb(total)} GB`} tone={total < cap ? 'good' : 'bad'} />
          <Stat label="Fits on one GPU?" value={total < cap * 0.9 ? 'Yes' : 'No'} tone={total < cap * 0.9 ? 'good' : 'bad'} />
          <Stat label="GPUs needed (sharded)" value={gpusNeeded} sub="at 90% use" />
        </>
      }
      controls={
        <>
          <Segmented value={mode} onChange={setMode} options={[{ value: 'train', label: 'Training' }, { value: 'infer', label: 'Inference' }]} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Model</div>
            <Segmented size="sm" value={model} onChange={setModel} options={MODEL_PRESETS.map((p, i) => ({ value: i, label: p.name.split(' ')[0] }))} />
          </div>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">GPU</div>
            <Segmented size="sm" value={gpu} onChange={setGpu} options={GPUS.map((x, i) => ({ value: i, label: x.name.replace('NVIDIA ', '') }))} />
          </div>
          <Slider label="Batch size" value={batch} min={1} max={64} onChange={setBatch} />
          <Slider label="Sequence length" value={seqLog} min={9} max={17} onChange={setSeqLog} format={(v) => (2 ** v).toLocaleString('en-US')} />
          {mode === 'train' ? (
            <>
              <Toggle checked={recompute} onChange={setRecompute} label="Activation checkpointing" description="Store only each layer's input; recompute the rest in the backward pass (~30% more compute)." />
              <Toggle checked={flash} onChange={setFlash} label="FlashAttention" description="Never materialise the full attention matrix." />
            </>
          ) : (
            <div>
              <div className="mb-1.5 text-sm font-semibold text-ink-soft">Weight precision</div>
              <Segmented size="sm" value={precision} onChange={setPrecision} options={(['bf16', 'int8', 'int4'] as Precision[]).map((p) => ({ value: p, label: `${p} (${BYTES_PER[p]} B)` }))} />
            </div>
          )}
        </>
      }
    >
      <ChartCard title={`${m.name} on ${g.name}`}>
        <StackBar parts={parts} capacity={cap} />
      </ChartCard>
      <Note>
        {mode === 'train'
          ? 'Mixed-precision Adam needs about 16 bytes per parameter before a single activation is stored, so a 7B model needs over 100 GB just for its states. Sharding (ZeRO/FSDP) spreads them across GPUs. Activations grow with batch × sequence length; checkpointing trades memory for recomputation.'
          : 'Serving needs the weights plus a KV cache that grows with batch size and context length. Long contexts and big batches are often limited by the cache, not the weights. Quantising weights to int8 or int4 halves or quarters their size.'}
      </Note>
    </LabFrame>
  );
}

/* --------------------------------- Roofline --------------------------------- */

export function RooflineLab(props: WidgetProps) {
  const [gpu, setGpu] = useState(2);
  const [mm, setMm] = useState(num(props, 'matmul', 4096));
  const [decodeBatch, setDecodeBatch] = useState(1);
  const g = GPUS[gpu];
  const ridge = ridgePoint(g);
  const ops = [
    { name: `Matmul ${mm}³`, I: matmulIntensity(mm, mm, mm).intensity, color: SERIES[0] },
    { name: 'Element-wise add', I: 1 / 6, color: SERIES[1] },
    { name: `LLM decode, batch ${decodeBatch}`, I: decodeBatch, color: SERIES[4] },
    { name: 'Softmax / LayerNorm', I: 1.5, color: SERIES[2] },
  ];
  const xs = Array.from({ length: 121 }, (_, i) => -1 + (i * 5) / 120);
  const perf = (I: number) => roofline(g, I) / 1e12;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Peak compute" value={`${g.tflops} TFLOP/s`} />
          <Stat label="Memory bandwidth" value={`${g.bwTBs} TB/s`} />
          <Stat label="Ridge point" value={`${fmt(ridge, 0)} FLOP/byte`} tone="brand" />
          <Stat label="Decode utilisation" value={pct(perf(decodeBatch) / g.tflops, 1)} tone={decodeBatch < ridge ? 'bad' : 'good'} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">GPU</div>
            <Segmented size="sm" value={gpu} onChange={setGpu} options={GPUS.map((x, i) => ({ value: i, label: x.name.replace('NVIDIA ', '') }))} />
          </div>
          <Slider label="Square matmul size" value={mm} min={16} max={8192} step={16} onChange={setMm} />
          <Slider label="Decode batch size" value={decodeBatch} min={1} max={512} onChange={setDecodeBatch} />
        </>
      }
    >
      <ChartCard title="Attainable performance vs arithmetic intensity (log–log)">
        <Plot
          height={props.compact ? 260 : 320}
          xDomain={[-1, 4]}
          yDomain={[-1, Math.log10(g.tflops) + 0.4]}
          xLabel="FLOPs per byte moved"
          yLabel="TFLOP/s"
          xFormat={(v) => (v >= 0 ? fmt(10 ** v, 0) : fmt(10 ** v, 1))}
          yFormat={(v) => fmt(10 ** v, v < 0 ? 1 : 0)}
          legend={ops.map((o) => ({ label: o.name, color: o.color, kind: 'dot' as const }))}
        >
          {(s) => (
            <>
              <Line s={s} xs={xs} ys={xs.map((x) => Math.log10(perf(10 ** x)))} color="var(--am-ink)" width={2.5} />
              <VLine s={s} x={Math.log10(ridge)} label="ridge" />
              {ops.map((o) => (
                <Dots key={o.name} s={s} points={[[Math.log10(o.I), Math.log10(perf(o.I))]]} color={o.color} r={6} />
              ))}
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Left of the ridge a kernel is memory-bound: it waits on data, so faster maths cannot help. Large matmuls reuse each byte many times and hit peak compute. Generating one token at batch 1 reads every weight to do two FLOPs each, so it sits far down the slope. Batching requests, quantising weights and fusing kernels all move work up the roof.</Note>
    </LabFrame>
  );
}

/* -------------------------------- Parallelism ------------------------------- */

export function ParallelismLab(props: WidgetProps) {
  const [params, setParams] = useState(num(props, 'params', 70));
  const [gpus, setGpus] = useState(64);
  const [tp, setTp] = useState(8);
  const [pp, setPp] = useState(2);
  const [zero, setZero] = useState<0 | 1 | 2 | 3>(1);
  const [micro, setMicro] = useState(16);
  const plan = planParallel({ params: params * 1e9, gpus, tp, pp, zero, microbatches: micro });
  const cap = 80 * GB;

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Data-parallel replicas" value={plan.dp} />
          <Stat label="Model states per GPU" value={`${gb(plan.total)} GB`} tone={plan.total < cap * 0.6 ? 'good' : 'bad'} sub="of 80 GB" />
          <Stat label="Pipeline bubble" value={pct(plan.bubble, 1)} tone={plan.bubble > 0.2 ? 'bad' : undefined} />
          <Stat label="Layout valid?" value={plan.valid ? 'Yes' : 'TP × PP must divide GPUs'} tone={plan.valid ? 'good' : 'bad'} />
        </>
      }
      controls={
        <>
          <Slider label="Model size (billions of parameters)" value={params} min={1} max={400} onChange={setParams} />
          <Slider label="GPUs" value={gpus} min={8} max={1024} step={8} onChange={setGpus} />
          <Slider label="Tensor parallel (within a node)" value={tp} min={1} max={8} onChange={setTp} />
          <Slider label="Pipeline stages" value={pp} min={1} max={16} onChange={setPp} />
          <Slider label="Micro-batches per step" value={micro} min={1} max={64} onChange={setMicro} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">ZeRO stage (sharding across data-parallel ranks)</div>
            <Segmented size="sm" value={zero} onChange={setZero} options={[{ value: 0, label: 'Off' }, { value: 1, label: '1: optimizer' }, { value: 2, label: '2: + grads' }, { value: 3, label: '3: + weights' }]} />
          </div>
        </>
      }
    >
      <ChartCard title="Model-state memory on each GPU (activations not included)">
        <StackBar
          parts={[
            { label: 'Weights', value: plan.weights, color: SERIES[0] },
            { label: 'Gradients', value: plan.grads, color: SERIES[1] },
            { label: 'Optimizer (fp32)', value: plan.optimizer, color: SERIES[4] },
          ]}
          capacity={cap}
        />
      </ChartCard>
      <Note>Tensor parallelism splits every matrix across GPUs in a node (fast NVLink needed). Pipeline parallelism gives each stage a slice of the layers, at the cost of a bubble of idle time, (p − 1)/(m + p − 1), that shrinks with more micro-batches. Data parallelism copies the model and splits the batch; ZeRO removes the copies by sharding optimizer states, then gradients, then weights.</Note>
    </LabFrame>
  );
}

/* ------------------------------- Quantisation ------------------------------- */

export function QuantizationLab(props: WidgetProps) {
  const [bits, setBits] = useState(num(props, 'bits', 4));
  const [group, setGroup] = useState<'tensor' | '128' | '32'>('tensor');
  const [outliers, setOutliers] = useState(true);
  const [seed, reroll] = useSeed();
  const weights = useMemo(() => {
    const rng = new Random(seed);
    return Array.from({ length: 4096 }, (_, i) => (outliers && i % 257 === 0 ? rng.normal(0, 1) * 12 : rng.normal(0, 1)));
  }, [seed, outliers]);
  const q = quantize(weights, bits, group === 'tensor' ? null : Number(group));
  const signal = weights.reduce((s, w) => s + w * w, 0) / weights.length;
  const sqnr = 10 * Math.log10(signal / Math.max(q.mse, 1e-12));
  const bins = Array.from({ length: 61 }, (_, i) => -4 + (i * 8) / 60);
  const hist = (vals: number[]) => {
    const h = new Array(bins.length - 1).fill(0);
    for (const v of vals) {
      const b = Math.floor(((v + 4) / 8) * (bins.length - 1));
      if (b >= 0 && b < h.length) h[b]++;
    }
    return h;
  };
  const hw = hist(weights);
  const hq = hist(q.deq);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Levels available" value={q.levels} />
          <Stat label="Memory vs bf16" value={`${fmt(bits / 16, 3)}×`} tone="brand" />
          <Stat label="Signal-to-noise" value={`${fmt(sqnr, 1)} dB`} tone={sqnr > 20 ? 'good' : 'bad'} />
          <Stat label="Mean squared error" value={fmt(q.mse, 4)} />
        </>
      }
      controls={
        <>
          <Slider label="Bits per weight" value={bits} min={2} max={8} onChange={setBits} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Scale shared by</div>
            <Segmented size="sm" value={group} onChange={setGroup} options={[{ value: 'tensor', label: 'Whole tensor' }, { value: '128', label: 'Groups of 128' }, { value: '32', label: 'Groups of 32' }]} />
          </div>
          <Toggle checked={outliers} onChange={setOutliers} label="Include outlier weights" description="Large outliers are common in real LLM weights and activations." />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New weights" />}
    >
      <ChartCard title="Weight values before (faint) and after quantisation">
        <Plot height={props.compact ? 220 : 260} xDomain={[-4, 4]} yDomain={[0, Math.max(...hw, ...hq) * 1.05]} xLabel="Weight value">
          {(s) => (
            <>
              <Bars s={s} bars={hw.map((v, i) => ({ x0: bins[i], x1: bins[i + 1], y: v }))} color="var(--am-line-strong)" gap={0} />
              <Bars s={s} bars={hq.map((v, i) => ({ x0: bins[i] + 0.02, x1: bins[i + 1] - 0.02, y: v }))} color={C.blue} gap={0} opacity={0.8} />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Absmax quantisation maps the largest weight to the top level, so one outlier stretches the scale and squeezes every normal weight into a few levels. Giving each small group its own scale (as GPTQ, AWQ and llama.cpp's formats do) fixes this for a little extra storage. 8-bit is nearly lossless; 4-bit with groups is the common sweet spot for serving.</Note>
    </LabFrame>
  );
}

/* --------------------------------- Batching --------------------------------- */

export function BatchingLab(props: WidgetProps) {
  const [rate, setRate] = useState(num(props, 'rate', 20));
  const [maxBatch, setMaxBatch] = useState(16);
  const [meanTokens, setMeanTokens] = useState(150);
  const [seed, reroll] = useSeed();
  const run = (mode: 'static' | 'continuous') => simulateBatching({ mode, maxBatch, ratePerSec: rate, meanTokens, requests: 500, baseMs: 20, perSeqMs: 0.6, rng: new Random(seed) });
  const res = useMemo(() => ({ s: run('static'), c: run('continuous') }), [rate, maxBatch, meanTokens, seed]); // eslint-disable-line react-hooks/exhaustive-deps
  const rows = [
    { k: 'Throughput (tokens/s)', s: fmt(res.s.throughput, 0), c: fmt(res.c.throughput, 0) },
    { k: 'Mean latency (s)', s: fmt(res.s.meanLatency, 2), c: fmt(res.c.meanLatency, 2) },
    { k: 'p95 latency (s)', s: fmt(res.s.p95Latency, 2), c: fmt(res.c.p95Latency, 2) },
    { k: 'Batch slots doing work', s: pct(res.s.utilisation, 0), c: pct(res.c.utilisation, 0) },
  ];

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Speed-up in throughput" value={`${fmt(res.c.throughput / res.s.throughput, 2)}×`} tone="brand" />
          <Stat label="Latency, static" value={`${fmt(res.s.meanLatency, 2)} s`} />
          <Stat label="Latency, continuous" value={`${fmt(res.c.meanLatency, 2)} s`} tone="good" />
          <Stat label="Requests simulated" value={500} />
        </>
      }
      controls={
        <>
          <Slider label="Requests per second" value={rate} min={1} max={80} onChange={setRate} />
          <Slider label="Max batch size" value={maxBatch} min={1} max={64} onChange={setMaxBatch} />
          <Slider label="Mean output length (tokens)" value={meanTokens} min={10} max={600} step={10} onChange={setMeanTokens} />
        </>
      }
      actions={<RerollButton onClick={reroll} label="New traffic" />}
    >
      <ChartCard title="Static vs continuous batching on the same traffic">
        <table className="w-full text-sm tabular">
          <thead>
            <tr className="text-left text-muted">
              <th className="py-1.5" />
              <th className="py-1.5">Static</th>
              <th className="py-1.5">Continuous</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.k} className="border-t border-line">
                <td className="py-2 text-ink-soft">{r.k}</td>
                <td className="py-2 text-ink">{r.s}</td>
                <td className="py-2 font-semibold text-ink">{r.c}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </ChartCard>
      <Note>Each decode step costs about the same whether it serves 1 sequence or 16, because it is dominated by reading the weights. Static batching waits for the longest request in a batch before starting the next one, so finished slots sit idle. Continuous batching (as in vLLM and TGI) refills a slot the moment a request finishes.</Note>
    </LabFrame>
  );
}

/* ------------------------------- Scaling laws ------------------------------- */

/**
 * Cuts a curve where it rises above the chart's top: the parts above become gaps, and the exact
 * crossing point is added so the line visibly leaves the plot instead of running along its edge.
 */
function clipTop(xs: number[], ys: number[], top: number): { xs: number[]; ys: number[] } {
  const ox: number[] = [];
  const oy: number[] = [];
  for (let i = 0; i < xs.length; i++) {
    if (i > 0 && ys[i - 1] <= top !== ys[i] <= top) {
      const t = (top - ys[i - 1]) / (ys[i] - ys[i - 1]);
      ox.push(xs[i - 1] + t * (xs[i] - xs[i - 1]));
      oy.push(top);
    }
    ox.push(xs[i]);
    oy.push(ys[i] <= top ? ys[i] : NaN);
  }
  return { xs: ox, ys: oy };
}

function lossCurve(ns: number[], compute: number) {
  return clipTop(ns, ns.map((n) => chinchillaLoss(10 ** n, compute / (6 * 10 ** n))), 4.2);
}

export function ScalingLawsLab(props: WidgetProps) {
  const [logC, setLogC] = useState(num(props, 'logC', 22));
  const [logN, setLogN] = useState(9.5);
  const C0 = 10 ** logC;
  const opt = computeOptimal(C0);
  const N = 10 ** logN;
  const D = C0 / (6 * N);
  const loss = chinchillaLoss(N, D);
  const ns = Array.from({ length: 81 }, (_, i) => 7 + (i * 6) / 80);
  const budgets = [20, 21, 22, 23, 24];

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label="Compute-optimal size" value={`${compactNum(opt.N)} params`} tone="brand" />
          <Stat label="…trained on" value={`${compactNum(opt.D)} tokens`} sub={`${fmt(opt.D / opt.N, 0)} tokens per parameter`} />
          <Stat label="Your model's loss" value={fmt(loss, 3)} sub={`optimum ${fmt(opt.loss, 3)}`} />
          <Stat label="Your tokens" value={compactNum(D)} />
        </>
      }
      controls={
        <>
          <Slider label="Compute budget (log₁₀ FLOPs)" value={logC} min={19} max={25} step={0.1} onChange={setLogC} format={(v) => `10^${fmt(v, 1)}`} />
          <Slider label="Your model size (log₁₀ params)" value={logN} min={7} max={12} step={0.05} onChange={setLogN} format={(v) => compactNum(10 ** v)} hint="Tokens = budget ÷ (6 × params)." />
        </>
      }
    >
      <ChartCard title="Predicted loss vs model size for fixed compute budgets (isoFLOP curves)">
        <Plot
          height={props.compact ? 260 : 320}
          xDomain={[7, 13]}
          yDomain={[1.6, 4.2]}
          xLabel="Parameters"
          xFormat={(v) => compactNum(10 ** v)}
          legend={budgets.map((b, i) => ({ label: `10^${b} FLOPs`, color: SERIES[i] }))}
        >
          {(s) => (
            <>
              {budgets.map((b, i) => (
                <Line key={b} s={s} {...lossCurve(ns, 10 ** b)} color={SERIES[i]} width={1.8} />
              ))}
              <Line s={s} {...lossCurve(ns, C0)} color="var(--am-ink)" width={2.6} />
              <Dots s={s} points={[[Math.log10(opt.N), opt.loss]]} color={C.green} r={6} />
              <Dots s={s} points={[[logN, Math.min(4.2, loss)]]} color={C.red} r={5} />
              <HLine s={s} y={1.69} label="irreducible loss E" />
            </>
          )}
        </Plot>
      </ChartCard>
      <Note>Uses the parametric fit from DeepMind's Chinchilla paper (Hoffmann et al., 2022): L = 1.69 + 406.4/N^0.34 + 410.7/D^0.28. For a fixed budget, too big a model sees too few tokens and too small a model wastes them, so each curve has a minimum (green). The fit's exact constants are debated, and practitioners often train smaller models far longer because they are cheaper to serve.</Note>
    </LabFrame>
  );
}

/* --------------------------------- RAG lab ---------------------------------- */

export function RagLab(props: WidgetProps) {
  const [method, setMethod] = useState<'bm25' | 'tfidf' | 'lsa'>(str(props, 'method', 'bm25'));
  const [chunkSize, setChunkSize] = useState(num(props, 'chunk', 30));
  const [topK, setTopK] = useState(2);
  const [qi, setQi] = useState(0);
  const index = useMemo(() => {
    const chunks = KNOWLEDGE_BASE.flatMap((d, doc) => chunkWords(d.text, chunkSize, Math.floor(chunkSize / 4)).map((text) => ({ doc, text })));
    const toks = chunks.map((c) => terms(c.text));
    const tf = tfidf(toks);
    let lsa: { vecs: number[][]; project: (q: number[]) => number[] } | null = null;
    if (method === 'lsa') {
      // Latent semantic analysis: dense vectors from the top eigenvectors of the term co-occurrence (XᵀX).
      const V = tf.vocab.length;
      const XtX = Array.from({ length: V }, (_, a) => Array.from({ length: V }, (_, b) => tf.vectors.reduce((s, v) => s + v[a] * v[b], 0)));
      const { vectors } = topEigen(XtX, 12, new Random(2), 60);
      const project = (v: number[]) => vectors.map((e) => e.reduce((s, x, i) => s + x * v[i], 0));
      lsa = { vecs: tf.vectors.map(project), project };
    }
    return { chunks, toks, tf, lsa };
  }, [chunkSize, method]);
  const score = (q: string) => {
    const qt = terms(q);
    if (method === 'bm25') return bm25(index.toks, qt);
    const qv = index.tf.vocab.map((w, i) => qt.filter((t) => t === w).length * index.tf.idf[i]);
    if (method === 'tfidf') return index.tf.vectors.map((v) => cosine(v, qv));
    return index.lsa!.vecs.map((v) => cosine(v, index.lsa!.project(qv)));
  };
  const rank = (q: string) =>
    score(q)
      .map((s, i) => ({ s, i }))
      .sort((a, b) => b.s - a.s);
  const recall = RAG_QUESTIONS.filter((rq) => rank(rq.q).slice(0, topK).some((r) => index.chunks[r.i].doc === rq.doc)).length / RAG_QUESTIONS.length;
  const cur = RAG_QUESTIONS[qi];
  const hits = rank(cur.q).slice(0, topK);
  const contextWords = hits.reduce((s, h) => s + index.chunks[h.i].text.split(' ').length, 0);

  return (
    <LabFrame
      compact={props.compact}
      stats={
        <>
          <Stat label={`Recall@${topK} on ${RAG_QUESTIONS.length} questions`} value={pct(recall, 0)} tone={recall > 0.85 ? 'good' : 'brand'} />
          <Stat label="Chunks indexed" value={index.chunks.length} />
          <Stat label="Context sent to the model" value={`${contextWords} words`} />
          <Stat label="Right document found?" value={hits.some((h) => index.chunks[h.i].doc === cur.doc) ? 'Yes' : 'No'} tone={hits.some((h) => index.chunks[h.i].doc === cur.doc) ? 'good' : 'bad'} />
        </>
      }
      controls={
        <>
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Retriever</div>
            <Segmented size="sm" value={method} onChange={setMethod} options={[{ value: 'bm25', label: 'BM25 (keywords)' }, { value: 'tfidf', label: 'TF-IDF cosine' }, { value: 'lsa', label: 'Dense (LSA)' }]} />
          </div>
          <Slider label="Chunk size (words)" value={chunkSize} min={8} max={60} onChange={setChunkSize} />
          <Slider label="Chunks retrieved (k)" value={topK} min={1} max={5} onChange={setTopK} />
          <div>
            <div className="mb-1.5 text-sm font-semibold text-ink-soft">Question</div>
            <select value={qi} onChange={(e) => setQi(Number(e.target.value))} className="w-full rounded-xl border border-line bg-surface px-3 py-2 text-sm text-ink">
              {RAG_QUESTIONS.map((q, i) => (
                <option key={i} value={i}>
                  {q.q}
                </option>
              ))}
            </select>
          </div>
        </>
      }
    >
      <ChartCard title={`Top ${topK} chunks for “${cur.q}”`}>
        <div className="space-y-2">
          {hits.map((h, rnk) => {
            const c = index.chunks[h.i];
            const right = c.doc === cur.doc;
            return (
              <div key={h.i} className={`rounded-xl border px-3 py-2 text-sm ${right ? 'border-emerald-400/50 bg-emerald-500/[0.06]' : 'border-line'}`}>
                <div className="mb-1 flex items-center justify-between text-xs font-semibold text-muted">
                  <span>
                    #{rnk + 1} · {KNOWLEDGE_BASE[c.doc].title} {right && <span className="text-good-ink">✓ answer document</span>}
                  </span>
                  <span className="font-mono">score {fmt(h.s, 3)}</span>
                </div>
                <div className="text-ink-soft">{c.text}</div>
              </div>
            );
          })}
        </div>
      </ChartCard>
      <Note>Retrieval-augmented generation (RAG) feeds the best-matching chunks to the language model as context. If the right chunk isn't retrieved, the model can't answer, so measure retrieval on its own (recall@k) before tuning prompts. Keyword methods miss paraphrases (“time off” vs “vacation”). The dense LSA vectors here are learned from just these eight documents, so they can't know those words either. Neural embedding models trained on huge corpora can, which is why production systems combine keyword and neural retrieval and add a reranker.</Note>
    </LabFrame>
  );
}
