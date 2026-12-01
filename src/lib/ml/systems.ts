/** Back-of-the-envelope models of ML systems: memory, compute, parallelism, quantisation, scaling, batching. */
import { Random } from '../random';

/* ----------------------------------- GPUs ----------------------------------- */

export interface Gpu {
  name: string;
  memGB: number;
  /** Dense BF16 tensor-core peak, TFLOP/s (vendor datasheet, no sparsity). */
  tflops: number;
  /** HBM bandwidth, TB/s. */
  bwTBs: number;
}

export const GPUS: Gpu[] = [
  { name: 'NVIDIA L4 (24 GB)', memGB: 24, tflops: 121, bwTBs: 0.3 },
  { name: 'NVIDIA A100 (80 GB)', memGB: 80, tflops: 312, bwTBs: 2.0 },
  { name: 'NVIDIA H100 SXM (80 GB)', memGB: 80, tflops: 989, bwTBs: 3.35 },
  { name: 'NVIDIA H200 (141 GB)', memGB: 141, tflops: 989, bwTBs: 4.8 },
];

/* ------------------------------ Model shapes ------------------------------- */

export interface ModelShape {
  name: string;
  layers: number;
  hidden: number;
  heads: number;
  kvHeads: number;
  vocab: number;
}

export const MODEL_PRESETS: ModelShape[] = [
  { name: '~1B (16 layers × 2048)', layers: 16, hidden: 2048, heads: 32, kvHeads: 8, vocab: 32000 },
  { name: '~7B (32 layers × 4096)', layers: 32, hidden: 4096, heads: 32, kvHeads: 8, vocab: 32000 },
  { name: '~13B (40 layers × 5120)', layers: 40, hidden: 5120, heads: 40, kvHeads: 8, vocab: 32000 },
  { name: '~70B (80 layers × 8192)', layers: 80, hidden: 8192, heads: 64, kvHeads: 8, vocab: 32000 },
];

/** Parameters of a standard transformer: ≈ 12·L·h² in the blocks plus the embedding table. */
export function paramCount(m: ModelShape): number {
  return 12 * m.layers * m.hidden * m.hidden + m.vocab * m.hidden;
}

export type Precision = 'fp32' | 'bf16' | 'int8' | 'int4';
export const BYTES_PER: Record<Precision, number> = { fp32: 4, bf16: 2, int8: 1, int4: 0.5 };

export interface TrainingMemory {
  weights: number;
  grads: number;
  optimizer: number;
  activations: number;
  total: number;
}

/**
 * Training memory in bytes on one GPU (no sharding). Mixed-precision Adam keeps bf16 weights and gradients,
 * fp32 master weights and two fp32 moments: 16 bytes per parameter. Activation memory per layer follows
 * Korthikanti et al. (2022): s·b·h·(34 + 5·a·s/h) bytes, the attention term vanishing with FlashAttention,
 * and only each layer's input (2·s·b·h bytes) kept under full recomputation.
 */
export function trainingMemory(m: ModelShape, opts: { batch: number; seq: number; optimizer: 'adam' | 'sgd'; recompute: boolean; flash: boolean }): TrainingMemory {
  const P = paramCount(m);
  const weights = 2 * P;
  const grads = 2 * P;
  const optimizer = opts.optimizer === 'adam' ? 12 * P : 8 * P;
  const sbh = opts.seq * opts.batch * m.hidden;
  const perLayer = opts.recompute ? 2 * sbh : sbh * (34 + (opts.flash ? 0 : (5 * m.heads * opts.seq) / m.hidden));
  const activations = perLayer * m.layers;
  return { weights, grads, optimizer, activations, total: weights + grads + optimizer + activations };
}

/** Inference memory in bytes: weights plus the KV cache for `batch` sequences of `tokens` tokens. */
export function inferenceMemory(m: ModelShape, opts: { precision: Precision; kvPrecision: Precision; batch: number; tokens: number }) {
  const weights = paramCount(m) * BYTES_PER[opts.precision];
  const headDim = m.hidden / m.heads;
  const kv = 2 * m.layers * m.kvHeads * headDim * BYTES_PER[opts.kvPrecision] * opts.tokens * opts.batch;
  return { weights, kv, total: weights + kv };
}

/* --------------------------------- Roofline --------------------------------- */

/** Attainable FLOP/s at a given arithmetic intensity (FLOPs per byte moved). */
export function roofline(gpu: Gpu, intensity: number): number {
  return Math.min(gpu.tflops * 1e12, intensity * gpu.bwTBs * 1e12);
}

/** Intensity at which a kernel stops being memory-bound. */
export function ridgePoint(gpu: Gpu): number {
  return (gpu.tflops * 1e12) / (gpu.bwTBs * 1e12);
}

/** bf16 matmul (M×K)·(K×N): FLOPs and bytes moved if each operand is read once and the result written once. */
export function matmulIntensity(M: number, K: number, N: number): { flops: number; bytes: number; intensity: number } {
  const flops = 2 * M * K * N;
  const bytes = 2 * (M * K + K * N + M * N);
  return { flops, bytes, intensity: flops / bytes };
}

/* -------------------------------- Parallelism ------------------------------- */

export interface ParallelPlan {
  params: number;
  gpus: number;
  tp: number;
  pp: number;
  zero: 0 | 1 | 2 | 3;
  microbatches: number;
}

/** Per-GPU memory for model states (bytes) and the pipeline bubble fraction for a 3-D parallel plan. */
export function planParallel(p: ParallelPlan) {
  const dp = Math.max(1, Math.floor(p.gpus / (p.tp * p.pp)));
  const local = p.params / (p.tp * p.pp);
  const weights = (2 * local) / (p.zero >= 3 ? dp : 1);
  const grads = (2 * local) / (p.zero >= 2 ? dp : 1);
  const optimizer = (12 * local) / (p.zero >= 1 ? dp : 1);
  const bubble = p.pp > 1 ? (p.pp - 1) / (p.microbatches + p.pp - 1) : 0;
  return { dp, weights, grads, optimizer, total: weights + grads + optimizer, bubble, valid: p.tp * p.pp * dp === p.gpus };
}

/* ------------------------------- Quantisation ------------------------------- */

/** Symmetric absmax quantisation, per tensor or per group of `group` values. Returns the dequantised values. */
export function quantize(values: readonly number[], bits: number, group: number | null): { deq: number[]; mse: number; maxErr: number; levels: number } {
  const qmax = 2 ** (bits - 1) - 1;
  const deq = new Array(values.length).fill(0);
  const size = group ?? values.length;
  for (let start = 0; start < values.length; start += size) {
    const end = Math.min(values.length, start + size);
    let amax = 0;
    for (let i = start; i < end; i++) amax = Math.max(amax, Math.abs(values[i]));
    const scale = amax / qmax || 1;
    for (let i = start; i < end; i++) deq[i] = Math.max(-qmax, Math.min(qmax, Math.round(values[i] / scale))) * scale;
  }
  let se = 0;
  let maxErr = 0;
  for (let i = 0; i < values.length; i++) {
    const e = values[i] - deq[i];
    se += e * e;
    maxErr = Math.max(maxErr, Math.abs(e));
  }
  return { deq, mse: se / Math.max(1, values.length), maxErr, levels: 2 * qmax + 1 };
}

/* ------------------------------- Scaling laws ------------------------------- */

/** Chinchilla's parametric fit (Hoffmann et al., 2022): L(N, D) = E + A/N^α + B/D^β. */
export const CHINCHILLA = { E: 1.69, A: 406.4, B: 410.7, alpha: 0.34, beta: 0.28 };

export function chinchillaLoss(N: number, D: number): number {
  const c = CHINCHILLA;
  return c.E + c.A / N ** c.alpha + c.B / D ** c.beta;
}

/** The model size that minimises loss for a compute budget C ≈ 6ND (golden-section search on log N). */
export function computeOptimal(C: number): { N: number; D: number; loss: number } {
  const f = (logN: number) => {
    const N = Math.exp(logN);
    return chinchillaLoss(N, C / (6 * N));
  };
  let a = Math.log(1e6);
  let b = Math.log(Math.min(1e14, C / 6 / 1e6));
  const g = (Math.sqrt(5) - 1) / 2;
  for (let i = 0; i < 120; i++) {
    const c1 = b - g * (b - a);
    const c2 = a + g * (b - a);
    if (f(c1) < f(c2)) b = c2;
    else a = c1;
  }
  const N = Math.exp((a + b) / 2);
  return { N, D: C / (6 * N), loss: chinchillaLoss(N, C / (6 * N)) };
}

/* -------------------------------- Batching sim ------------------------------ */

export interface BatchingResult {
  throughput: number;
  meanLatency: number;
  p95Latency: number;
  utilisation: number;
}

/**
 * Discrete-step simulation of an LLM server decoding requests. Each decode step takes
 * baseMs + perSeqMs × active sequences (decoding is memory-bound, so batching is nearly free).
 * Static batching runs a batch until its longest request finishes; continuous batching refills
 * free slots at every step.
 */
export function simulateBatching(opts: { mode: 'static' | 'continuous'; maxBatch: number; ratePerSec: number; meanTokens: number; requests: number; baseMs: number; perSeqMs: number; rng: Random }): BatchingResult {
  const arrivals: number[] = [];
  let t = 0;
  for (let i = 0; i < opts.requests; i++) {
    t += opts.rng.exponential(opts.ratePerSec) * 1000;
    arrivals.push(t);
  }
  const lengths = arrivals.map(() => Math.max(1, Math.round(opts.rng.exponential(1 / opts.meanTokens))));
  const done = new Array(opts.requests).fill(0);
  let clock = 0;
  let next = 0;
  let active: { id: number; left: number }[] = [];
  let busySlots = 0;
  let steps = 0;
  let tokens = 0;
  while (next < opts.requests || active.length) {
    const canAdmit = opts.mode === 'continuous' || active.length === 0;
    if (canAdmit) {
      while (next < opts.requests && arrivals[next] <= clock && active.length < opts.maxBatch) {
        active.push({ id: next, left: lengths[next] });
        next++;
      }
    }
    if (!active.length) {
      clock = Math.max(clock, arrivals[next]);
      continue;
    }
    clock += opts.baseMs + opts.perSeqMs * active.length;
    steps++;
    busySlots += active.filter((a) => a.left > 0).length;
    for (const a of active) {
      if (a.left > 0) {
        a.left--;
        tokens++;
        if (a.left === 0) done[a.id] = clock;
      }
    }
    if (opts.mode === 'continuous') active = active.filter((a) => a.left > 0);
    else if (active.every((a) => a.left === 0)) active = [];
  }
  const lat = done.map((d, i) => (d - arrivals[i]) / 1000).sort((a, b) => a - b);
  return {
    throughput: tokens / (clock / 1000),
    meanLatency: lat.reduce((s, v) => s + v, 0) / lat.length,
    p95Latency: lat[Math.floor(0.95 * (lat.length - 1))],
    utilisation: busySlots / Math.max(1, steps * opts.maxBatch),
  };
}
