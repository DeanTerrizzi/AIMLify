import { makeDataset, type Dataset2D, type Labeled } from './data';
import { Random } from '../random';

/*
 * A tiny mixture-of-experts classifier for the MoE lab. A linear router scores E small ReLU experts for each
 * 2-D point; the top k run, weighted by the router's softmax probabilities (Switch-style, not renormalised,
 * so the router learns even with k = 1). Experts accept at most a set number of tokens per batch; tokens
 * beyond that are dropped and contribute nothing. Two balancing methods are available: the Switch auxiliary
 * loss, and the bias adjustment that DeepSeek-V3 uses, which shifts only the selection, not the weights.
 */

export type Balancing = 'none' | 'aux' | 'bias';

export interface MoEConfig {
  topK: number;
  balancing: Balancing;
  /** Capacity factor; null means no limit. */
  capacity: number | null;
  auxWeight: number;
  biasSpeed: number;
  lr: number;
}

export const MOE_DEFAULTS: Omit<MoEConfig, 'topK' | 'balancing' | 'capacity'> = { auxWeight: 0.1, biasSpeed: 0.02, lr: 0.02 };

export const MOE_HIDDEN = 6;

export interface MoE {
  E: number;
  H: number;
  /** All trainable parameters: router weights (E×2), router biases (E), W1 (E×H×2), b1 (E×H), W2 (E×H), b2 (E). */
  theta: Float64Array;
  /** Selection biases for bias balancing. Not trained by gradient. */
  bias: Float64Array;
  m: Float64Array;
  v: Float64Array;
  t: number;
}

interface Offsets {
  wr: number;
  br: number;
  w1: number;
  b1: number;
  w2: number;
  b2: number;
  size: number;
}

function offsets(E: number, H: number): Offsets {
  const wr = 0;
  const br = wr + 2 * E;
  const w1 = br + E;
  const b1 = w1 + 2 * E * H;
  const w2 = b1 + E * H;
  const b2 = w2 + E * H;
  return { wr, br, w1, b1, w2, b2, size: b2 + E };
}

export function createMoE(E: number, rng: Random, H = MOE_HIDDEN): MoE {
  const o = offsets(E, H);
  const theta = new Float64Array(o.size);
  for (let i = 0; i < 2 * E; i++) theta[o.wr + i] = rng.normal(0, 0.3);
  for (let i = 0; i < 2 * E * H; i++) theta[o.w1 + i] = rng.normal(0, Math.sqrt(2 / 2));
  for (let i = 0; i < E * H; i++) theta[o.w2 + i] = rng.normal(0, Math.sqrt(2 / H));
  return { E, H, theta, bias: new Float64Array(E), m: new Float64Array(o.size), v: new Float64Array(o.size), t: 0 };
}

/** Router probabilities (softmax over all experts) for one point, written into `p`. */
function routerProbs(model: MoE, o: Offsets, x: number, y: number, p: Float64Array): void {
  const { E, theta } = model;
  let max = -Infinity;
  for (let e = 0; e < E; e++) {
    const z = theta[o.wr + 2 * e] * x + theta[o.wr + 2 * e + 1] * y + theta[o.br + e];
    p[e] = z;
    if (z > max) max = z;
  }
  let sum = 0;
  for (let e = 0; e < E; e++) {
    p[e] = Math.exp(p[e] - max);
    sum += p[e];
  }
  for (let e = 0; e < E; e++) p[e] /= sum;
}

/** The k experts with the highest selection score (log-probability plus bias), best first. */
function select(model: MoE, p: Float64Array, k: number, out: number[]): void {
  out.length = 0;
  for (let j = 0; j < k; j++) {
    let best = -1;
    let bestScore = -Infinity;
    for (let e = 0; e < model.E; e++) {
      if (out.includes(e)) continue;
      const score = Math.log(p[e] + 1e-300) + model.bias[e];
      if (score > bestScore) {
        bestScore = score;
        best = e;
      }
    }
    out.push(best);
  }
}

/** One expert's output logit; fills `hidden` with its ReLU activations. */
function expertOut(model: MoE, o: Offsets, e: number, x: number, y: number, hidden: Float64Array): number {
  const { H, theta } = model;
  let out = theta[o.b2 + e];
  for (let h = 0; h < H; h++) {
    const i = e * H + h;
    const a = theta[o.w1 + 2 * i] * x + theta[o.w1 + 2 * i + 1] * y + theta[o.b1 + i];
    const r = a > 0 ? a : 0;
    hidden[h] = r;
    out += theta[o.w2 + i] * r;
  }
  return out;
}

/** The model's probability of class 1 at a point, with no capacity limit (as when serving one token). */
export function moePredict(model: MoE, x: number, y: number, k: number): number {
  const o = offsets(model.E, model.H);
  const p = new Float64Array(model.E);
  const hidden = new Float64Array(model.H);
  const sel: number[] = [];
  routerProbs(model, o, x, y, p);
  select(model, p, Math.min(k, model.E), sel);
  let z = 0;
  for (const e of sel) z += p[e] * expertOut(model, o, e, x, y, hidden);
  return 1 / (1 + Math.exp(-z));
}

/** The expert that would be chosen first for a point. */
export function topExpert(model: MoE, x: number, y: number): number {
  const o = offsets(model.E, model.H);
  const p = new Float64Array(model.E);
  routerProbs(model, o, x, y, p);
  const sel: number[] = [];
  select(model, p, 1, sel);
  return sel[0];
}

export interface StepStats {
  /** Share of all expert slots taken by each expert, before capacity limits. Sums to 1. */
  loads: number[];
  /** Share of expert slots dropped because an expert was full. */
  dropped: number;
  /** Training accuracy, with dropped slots contributing nothing. */
  accuracy: number;
  loss: number;
}

/** The most tokens one expert accepts per batch, or Infinity with no limit. */
export function expertCapacity(n: number, k: number, E: number, factor: number | null): number {
  return factor === null ? Infinity : Math.floor((factor * n * k) / E);
}

/**
 * The gradient of the mean cross-entropy (plus the auxiliary loss, when that balancing is chosen) with respect
 * to every trainable parameter, for the batch routed as it is now. `objective` is the value differentiated.
 */
export function moeGradient(model: MoE, data: readonly Labeled[], cfg: MoEConfig): { grad: Float64Array; stats: StepStats; objective: number } {
  const { E, H, theta } = model;
  const o = offsets(E, H);
  const n = data.length;
  const k = Math.min(cfg.topK, E);
  const cap = expertCapacity(n, k, E, cfg.capacity);
  const grad = new Float64Array(o.size);
  const p = new Float64Array(E);
  const hidden = new Float64Array(H);
  const used = new Int32Array(E);
  const assigned = new Float64Array(E);
  const meanProb = new Float64Array(E);
  const probs = new Float64Array(n * E);
  const sel: number[] = [];
  let correct = 0;
  let loss = 0;
  let dropped = 0;

  const kept: boolean[] = [];
  const outs: number[] = [];
  for (let i = 0; i < n; i++) {
    const d = data[i];
    routerProbs(model, o, d.x, d.y, p);
    probs.set(p, i * E);
    for (let e = 0; e < E; e++) meanProb[e] += p[e] / n;
    select(model, p, k, sel);
    let z = 0;
    kept.length = 0;
    outs.length = 0;
    for (const e of sel) {
      assigned[e] += 1;
      const ok = used[e] < cap;
      kept.push(ok);
      if (ok) {
        used[e] += 1;
        const out = expertOut(model, o, e, d.x, d.y, hidden);
        outs.push(out);
        z += p[e] * out;
      } else {
        dropped += 1;
        outs.push(0);
      }
    }
    const prob = 1 / (1 + Math.exp(-z));
    loss -= d.label ? Math.log(prob + 1e-12) : Math.log(1 - prob + 1e-12);
    if ((prob >= 0.5 ? 1 : 0) === d.label) correct += 1;
    const dz = (prob - d.label) / n;

    // Backward through the experts that ran, and through the gate probabilities into the router.
    let weighted = 0;
    const gateGrad = new Float64Array(E);
    sel.forEach((e, j) => {
      if (!kept[j]) return;
      gateGrad[e] = dz * outs[j];
      weighted += p[e] * gateGrad[e];
      const dOut = dz * p[e];
      expertOut(model, o, e, d.x, d.y, hidden);
      grad[o.b2 + e] += dOut;
      for (let h = 0; h < H; h++) {
        const idx = e * H + h;
        grad[o.w2 + idx] += dOut * hidden[h];
        if (hidden[h] > 0) {
          const da = dOut * theta[o.w2 + idx];
          grad[o.w1 + 2 * idx] += da * d.x;
          grad[o.w1 + 2 * idx + 1] += da * d.y;
          grad[o.b1 + idx] += da;
        }
      }
    });
    for (let e = 0; e < E; e++) {
      const dr = p[e] * (gateGrad[e] - weighted);
      grad[o.wr + 2 * e] += dr * d.x;
      grad[o.wr + 2 * e + 1] += dr * d.y;
      grad[o.br + e] += dr;
    }
  }

  const slots = n * k;
  const f = Array.from(assigned, (a) => a / slots);
  const stats = { loads: f, dropped: dropped / slots, accuracy: correct / n, loss: loss / n };
  let aux = 0;
  if (cfg.balancing === 'aux') {
    for (let e = 0; e < E; e++) aux += cfg.auxWeight * E * f[e] * meanProb[e];
    // Switch loss: auxWeight · E · Σ f_e P_e, with P_e the mean router probability. f is treated as a constant.
    const scale = (cfg.auxWeight * E) / n;
    for (let i = 0; i < n; i++) {
      const d = data[i];
      let mix = 0;
      for (let e = 0; e < E; e++) mix += f[e] * probs[i * E + e];
      for (let e = 0; e < E; e++) {
        const dr = scale * probs[i * E + e] * (f[e] - mix);
        grad[o.wr + 2 * e] += dr * d.x;
        grad[o.wr + 2 * e + 1] += dr * d.y;
        grad[o.br + e] += dr;
      }
    }
  }
  return { grad, stats, objective: stats.loss + aux };
}

/**
 * One full-batch Adam step on the data. Returns statistics for the batch as it was routed in this step. With
 * `train` false, only the statistics are computed and the model is left unchanged.
 */
export function moeStep(model: MoE, data: readonly Labeled[], cfg: MoEConfig, train = true): StepStats {
  const { grad, stats } = moeGradient(model, data, cfg);
  if (!train) return stats;
  const { E, theta } = model;
  const f = stats.loads;

  // Adam.
  model.t += 1;
  const b1 = 0.9;
  const b2 = 0.999;
  const c1 = 1 - b1 ** model.t;
  const c2 = 1 - b2 ** model.t;
  for (let i = 0; i < theta.length; i++) {
    model.m[i] = b1 * model.m[i] + (1 - b1) * grad[i];
    model.v[i] = b2 * model.v[i] + (1 - b2) * grad[i] * grad[i];
    theta[i] -= (cfg.lr * (model.m[i] / c1)) / (Math.sqrt(model.v[i] / c2) + 1e-8);
  }

  if (cfg.balancing === 'bias') {
    for (let e = 0; e < E; e++) model.bias[e] += cfg.biasSpeed * Math.sign(1 / E - f[e]);
  }

  return stats;
}

export function moeTask(kind: Dataset2D, seed: number): Labeled[] {
  return makeDataset(kind, 300, kind === 'spiral' ? 0.03 : 0.06, new Random(seed));
}

/** Largest expert share divided by the even share 1/E: 1 is perfectly balanced, E means one expert takes all. */
export function imbalance(loads: readonly number[]): number {
  return Math.max(...loads) * loads.length;
}
