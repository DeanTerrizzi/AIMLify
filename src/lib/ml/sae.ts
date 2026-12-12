import { Random } from '../random';

/*
 * A toy superposition setting and a sparse autoencoder (SAE) for the SAE lab.
 *
 * K "true" features are unit directions in 2-D, spread evenly round the circle. Each input switches every
 * feature on independently with probability p, at a random strength, and adds them up (inputs with no
 * feature at all are redrawn). With K > 2 the
 * features are in superposition: no linear map can read them all back out, but because few are active at
 * once, a dictionary of directions can still explain each input.
 *
 * The SAE has m latents: f = ReLU(W_enc (a − b_dec) + b_enc) and â = W_dec f + b_dec, with the decoder's
 * columns kept at unit length. Sparsity comes from an L1 penalty on f, or from keeping only the k largest
 * latents for each input (TopK), or not at all.
 */

export type SparsityMethod = 'none' | 'l1' | 'topk';

export interface SAEConfig {
  method: SparsityMethod;
  /** L1 penalty weight λ. */
  l1: number;
  /** Latents kept per input with TopK. */
  k: number;
  lr: number;
}

export const SAE_DEFAULTS = { l1: 0.2, lr: 0.02 };

/** L1 strengths offered in the lab. */
export const L1_STRENGTHS = { weak: 0.05, medium: 0.2, strong: 0.4 } as const;

export interface ToyData {
  /** The true feature directions. */
  features: [number, number][];
  /** Inputs as x, y pairs. */
  a: Float64Array;
  /** Which features each input contains. */
  active: number[][];
  n: number;
}

export interface SAE {
  m: number;
  /** Encoder weights, m rows of 2. */
  we: Float64Array;
  be: Float64Array;
  /** Decoder columns, m columns of 2 stored as m pairs, each of unit length. */
  wd: Float64Array;
  bd: Float64Array;
  adamM: Float64Array;
  adamV: Float64Array;
  t: number;
}

export interface SAEStats {
  /** Fraction of the inputs' variance the reconstructions explain. */
  explained: number;
  /** Average number of active latents per input. */
  l0: number;
  /** Share of inputs on which each latent fires. */
  freq: number[];
  /** Average size of reconstructions relative to inputs, over inputs with one feature. Below 1 means shrinkage. */
  shrinkage: number;
  loss: number;
}

const STRENGTH: [number, number] = [0.4, 1];

export function toyFeatures(K: number): [number, number][] {
  return Array.from({ length: K }, (_, i) => {
    const angle = Math.PI / 2 + (2 * Math.PI * i) / K;
    return [Math.cos(angle), Math.sin(angle)];
  });
}

/**
 * Draws n inputs. Each feature is on independently with probability p, but inputs with no feature at all
 * are drawn again: real activations are never exactly zero.
 */
export function sampleToy(K: number, n: number, p: number, rng: Random): ToyData {
  const features = toyFeatures(K);
  const a = new Float64Array(2 * n);
  const active: number[][] = [];
  for (let i = 0; i < n; i++) {
    const on: number[] = [];
    let x = 0;
    let y = 0;
    // An attempt that switches nothing on leaves x and y at zero, so they need no resetting.
    while (on.length === 0) {
      for (let k = 0; k < K; k++) {
        if (rng.next() < p) {
          const s = rng.uniform(STRENGTH[0], STRENGTH[1]);
          x += s * features[k][0];
          y += s * features[k][1];
          on.push(k);
        }
      }
    }
    a[2 * i] = x;
    a[2 * i + 1] = y;
    active.push(on);
  }
  return { features, a, active, n };
}

/** Average number of features per input. */
export function featuresPerInput(data: ToyData): number {
  return data.active.reduce((sum, on) => sum + on.length, 0) / data.n;
}

/** Parameters packed for Adam: we (2m) | be (m) | wd (2m) | bd (2). */
const size = (m: number) => 5 * m + 2;

export function createSAE(m: number, rng: Random): SAE {
  const wd = new Float64Array(2 * m);
  for (let j = 0; j < m; j++) {
    const angle = rng.uniform(0, 2 * Math.PI);
    wd[2 * j] = Math.cos(angle);
    wd[2 * j + 1] = Math.sin(angle);
  }
  // Encoder rows start as the decoder columns, a common initialisation.
  const we = Float64Array.from(wd);
  return { m, we, be: new Float64Array(m), wd, bd: new Float64Array(2), adamM: new Float64Array(size(m)), adamV: new Float64Array(size(m)), t: 0 };
}

/** Latent activations for one input. */
export function saeEncode(sae: SAE, x: number, y: number, cfg: Pick<SAEConfig, 'method' | 'k'>): Float64Array {
  const { m, we, be, bd } = sae;
  const cx = x - bd[0];
  const cy = y - bd[1];
  const f = new Float64Array(m);
  for (let j = 0; j < m; j++) f[j] = Math.max(0, we[2 * j] * cx + we[2 * j + 1] * cy + be[j]);
  if (cfg.method === 'topk' && cfg.k < m) {
    const order = Array.from({ length: m }, (_, j) => j).sort((p, q) => f[q] - f[p]);
    for (let r = cfg.k; r < m; r++) f[order[r]] = 0;
  }
  return f;
}

export function saeDecode(sae: SAE, f: Float64Array): [number, number] {
  let x = sae.bd[0];
  let y = sae.bd[1];
  for (let j = 0; j < sae.m; j++) {
    x += sae.wd[2 * j] * f[j];
    y += sae.wd[2 * j + 1] * f[j];
  }
  return [x, y];
}

/** Packed gradient of the loss (layout as in adamM) and the statistics, for the whole dataset. */
export function saeGradient(sae: SAE, data: ToyData, cfg: SAEConfig, withGrad = true): { grad: Float64Array; stats: SAEStats } {
  const train = withGrad;
  const { m } = sae;
  const n = data.n;
  const lambda = cfg.method === 'l1' ? cfg.l1 : 0;
  const grad = new Float64Array(size(m));
  const gWe = 0;
  const gBe = 2 * m;
  const gWd = 3 * m;
  const gBd = 5 * m;
  const fires = new Array<number>(m).fill(0);
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += data.a[2 * i] / n;
    my += data.a[2 * i + 1] / n;
  }
  let sse = 0;
  let sst = 0;
  let l1sum = 0;
  let l0sum = 0;
  let nonzero = 0;
  let shrinkNum = 0;
  let shrinkDen = 0;
  for (let i = 0; i < n; i++) {
    const ax = data.a[2 * i];
    const ay = data.a[2 * i + 1];
    const f = saeEncode(sae, ax, ay, cfg);
    const [rx, ry] = saeDecode(sae, f);
    const ex = rx - ax;
    const ey = ry - ay;
    sse += ex * ex + ey * ey;
    sst += (ax - mx) ** 2 + (ay - my) ** 2;
    let active = 0;
    for (let j = 0; j < m; j++) {
      if (f[j] > 0) {
        active += 1;
        fires[j] += 1;
        l1sum += f[j];
      }
    }
    if (data.active[i].length > 0) {
      nonzero += 1;
      l0sum += active;
    }
    if (data.active[i].length === 1) {
      shrinkNum += Math.hypot(rx, ry);
      shrinkDen += Math.hypot(ax, ay);
    }
    if (!train) continue;
    const dx = (2 * ex) / n;
    const dy = (2 * ey) / n;
    grad[gBd] += dx;
    grad[gBd + 1] += dy;
    const cx = ax - sae.bd[0];
    const cy = ay - sae.bd[1];
    for (let j = 0; j < m; j++) {
      if (f[j] <= 0) continue;
      grad[gWd + 2 * j] += dx * f[j];
      grad[gWd + 2 * j + 1] += dy * f[j];
      const df = sae.wd[2 * j] * dx + sae.wd[2 * j + 1] * dy + lambda / n;
      grad[gWe + 2 * j] += df * cx;
      grad[gWe + 2 * j + 1] += df * cy;
      grad[gBe + j] += df;
      grad[gBd] -= df * sae.we[2 * j];
      grad[gBd + 1] -= df * sae.we[2 * j + 1];
    }
  }
  const stats: SAEStats = {
    explained: sst > 0 ? 1 - sse / sst : 1,
    l0: nonzero > 0 ? l0sum / nonzero : 0,
    freq: fires.map((c) => c / n),
    shrinkage: shrinkDen > 0 ? shrinkNum / shrinkDen : 1,
    loss: sse / n + (lambda * l1sum) / n,
  };
  return { grad, stats };
}

/**
 * One full-batch training step with Adam, followed by rescaling the decoder's columns to unit length (or just
 * an evaluation when train is false). Returns statistics measured before the update.
 */
export function saeStep(sae: SAE, data: ToyData, cfg: SAEConfig, train = true): SAEStats {
  const { grad, stats } = saeGradient(sae, data, cfg, train);
  if (train) adamUpdate(sae, grad, cfg.lr);
  return stats;
}

function adamUpdate(sae: SAE, grad: Float64Array, lr: number) {
  const { m } = sae;
  const b1 = 0.9;
  const b2 = 0.999;
  sae.t += 1;
  const c1 = 1 - b1 ** sae.t;
  const c2 = 1 - b2 ** sae.t;
  const blocks: [Float64Array, number][] = [
    [sae.we, 0],
    [sae.be, 2 * m],
    [sae.wd, 3 * m],
    [sae.bd, 5 * m],
  ];
  for (const [arr, off] of blocks) {
    for (let i = 0; i < arr.length; i++) {
      const g = grad[off + i];
      sae.adamM[off + i] = b1 * sae.adamM[off + i] + (1 - b1) * g;
      sae.adamV[off + i] = b2 * sae.adamV[off + i] + (1 - b2) * g * g;
      arr[i] -= (lr * (sae.adamM[off + i] / c1)) / (Math.sqrt(sae.adamV[off + i] / c2) + 1e-8);
    }
  }
  for (let j = 0; j < m; j++) {
    const len = Math.hypot(sae.wd[2 * j], sae.wd[2 * j + 1]) || 1;
    sae.wd[2 * j] /= len;
    sae.wd[2 * j + 1] /= len;
  }
}

/** For each true feature, the largest cosine similarity with any live decoder direction. */
export function featureMatch(sae: SAE, features: [number, number][], freq?: number[]): number[] {
  return features.map(([fx, fy]) => {
    let best = -1;
    for (let j = 0; j < sae.m; j++) {
      if (freq && freq[j] === 0) continue;
      best = Math.max(best, sae.wd[2 * j] * fx + sae.wd[2 * j + 1] * fy);
    }
    return best;
  });
}

/** A feature counts as found when some live latent's direction is within about 18 degrees of it. */
export const FOUND_COSINE = 0.95;
