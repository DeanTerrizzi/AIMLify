/** Neural-network maths behind the labs: a small MLP with backprop, optimisers on 2-D surfaces, convolution. */
import { Random } from '../random';
import type { Vec2 } from './models';

/* -------------------------------- Activations ------------------------------- */

export type Act = 'relu' | 'tanh' | 'sigmoid' | 'linear';

export function activate(act: Act, z: number): number {
  switch (act) {
    case 'relu':
      return z > 0 ? z : 0;
    case 'tanh':
      return Math.tanh(z);
    case 'sigmoid':
      return 1 / (1 + Math.exp(-z));
    default:
      return z;
  }
}

/** Derivative of the activation, written in terms of the pre-activation z. */
export function activateGrad(act: Act, z: number): number {
  switch (act) {
    case 'relu':
      return z > 0 ? 1 : 0;
    case 'tanh': {
      const t = Math.tanh(z);
      return 1 - t * t;
    }
    case 'sigmoid': {
      const s = 1 / (1 + Math.exp(-z));
      return s * (1 - s);
    }
    default:
      return 1;
  }
}

export type Init = 'small' | 'xavier' | 'he';

/** Standard deviation of initial weights for a layer with `fanIn` inputs and `fanOut` outputs. */
export function initStd(init: Init, fanIn: number, fanOut: number): number {
  if (init === 'he') return Math.sqrt(2 / fanIn);
  if (init === 'xavier') return Math.sqrt(2 / (fanIn + fanOut));
  return 0.01;
}

/* ------------------------------------ MLP ----------------------------------- */

export interface MLP {
  sizes: number[];
  act: Act;
  /** W[l] has shape sizes[l+1] × sizes[l], stored row-major. */
  W: Float64Array[];
  b: Float64Array[];
}

export function createMLP(sizes: number[], act: Act, rng: Random, init: Init = act === 'relu' ? 'he' : 'xavier'): MLP {
  const W: Float64Array[] = [];
  const b: Float64Array[] = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const std = initStd(init, sizes[l], sizes[l + 1]);
    W.push(Float64Array.from({ length: sizes[l + 1] * sizes[l] }, () => rng.normal(0, std)));
    b.push(new Float64Array(sizes[l + 1]));
  }
  return { sizes, act, W, b };
}

export function cloneMLP(net: MLP): MLP {
  return { sizes: [...net.sizes], act: net.act, W: net.W.map((w) => w.slice()), b: net.b.map((v) => v.slice()) };
}

/** Forward pass. Hidden layers use net.act; the single output unit is a logit (sigmoid applied by callers). */
export function forward(net: MLP, input: ArrayLike<number>): { a: Float64Array[]; z: Float64Array[] } {
  const a: Float64Array[] = [Float64Array.from(input)];
  const z: Float64Array[] = [];
  const L = net.sizes.length - 1;
  for (let l = 0; l < L; l++) {
    const nin = net.sizes[l];
    const nout = net.sizes[l + 1];
    const zl = new Float64Array(nout);
    const al = new Float64Array(nout);
    const W = net.W[l];
    const prev = a[l];
    for (let i = 0; i < nout; i++) {
      let s = net.b[l][i];
      for (let j = 0; j < nin; j++) s += W[i * nin + j] * prev[j];
      zl[i] = s;
      al[i] = l === L - 1 ? s : activate(net.act, s);
    }
    z.push(zl);
    a.push(al);
  }
  return { a, z };
}

export function predictProb(net: MLP, input: ArrayLike<number>): number {
  const { a } = forward(net, input);
  return 1 / (1 + Math.exp(-a[a.length - 1][0]));
}

/** One step of mini-batch gradient descent on binary cross-entropy. Returns the batch's mean loss. */
export function trainStep(net: MLP, xs: readonly ArrayLike<number>[], ys: readonly number[], lr: number, l2 = 0): number {
  const L = net.sizes.length - 1;
  const gW = net.W.map((w) => new Float64Array(w.length));
  const gb = net.b.map((v) => new Float64Array(v.length));
  let loss = 0;
  for (let n = 0; n < xs.length; n++) {
    const { a, z } = forward(net, xs[n]);
    const logit = a[L][0];
    const p = 1 / (1 + Math.exp(-logit));
    const y = ys[n];
    loss += Math.max(logit, 0) - logit * y + Math.log(1 + Math.exp(-Math.abs(logit)));
    // dL/dlogit for sigmoid + cross-entropy is simply p − y.
    let delta = new Float64Array([p - y]);
    for (let l = L - 1; l >= 0; l--) {
      const nin = net.sizes[l];
      const nout = net.sizes[l + 1];
      for (let i = 0; i < nout; i++) {
        gb[l][i] += delta[i];
        for (let j = 0; j < nin; j++) gW[l][i * nin + j] += delta[i] * a[l][j];
      }
      if (l > 0) {
        const next = new Float64Array(nin);
        for (let j = 0; j < nin; j++) {
          let s = 0;
          for (let i = 0; i < nout; i++) s += net.W[l][i * nin + j] * delta[i];
          next[j] = s * activateGrad(net.act, z[l - 1][j]);
        }
        delta = next;
      }
    }
  }
  const m = xs.length || 1;
  for (let l = 0; l < L; l++) {
    for (let k = 0; k < net.W[l].length; k++) net.W[l][k] -= lr * (gW[l][k] / m + l2 * net.W[l][k]);
    for (let k = 0; k < net.b[l].length; k++) net.b[l][k] -= lr * (gb[l][k] / m);
  }
  return loss / m;
}

export function countParams(sizes: readonly number[]): number {
  let n = 0;
  for (let l = 0; l < sizes.length - 1; l++) n += sizes[l] * sizes[l + 1] + sizes[l + 1];
  return n;
}

/**
 * Forward and backward statistics through a deep stack of identical layers on random data:
 * the standard deviation of activations at each layer and the norm of the loss gradient
 * with respect to each layer's weights. Shows vanishing and exploding signals.
 */
export function deepStats(depth: number, width: number, act: Act, init: Init, rng: Random, batch = 32): { actStd: number[]; gradNorm: number[] } {
  const sizes = [width, ...Array.from({ length: depth }, () => width)];
  const net: MLP = { sizes, act, W: [], b: [] };
  for (let l = 0; l < depth; l++) {
    const std = initStd(init, width, width);
    net.W.push(Float64Array.from({ length: width * width }, () => rng.normal(0, std)));
    net.b.push(new Float64Array(width));
  }
  const actSum = new Array(depth).fill(0);
  const actSq = new Array(depth).fill(0);
  const gradSq = new Array(depth).fill(0);
  for (let n = 0; n < batch; n++) {
    const x = Float64Array.from({ length: width }, () => rng.normal(0, 1));
    // Every layer (including the last) applies the activation in this experiment.
    const a: Float64Array[] = [x];
    const z: Float64Array[] = [];
    for (let l = 0; l < depth; l++) {
      const zl = new Float64Array(width);
      const al = new Float64Array(width);
      for (let i = 0; i < width; i++) {
        let s = 0;
        for (let j = 0; j < width; j++) s += net.W[l][i * width + j] * a[l][j];
        zl[i] = s;
        al[i] = activate(act, s);
        actSum[l] += al[i];
        actSq[l] += al[i] * al[i];
      }
      z.push(zl);
      a.push(al);
    }
    // Loss = sum of outputs times a random sign pattern, so the top gradient has unit scale.
    let delta = Float64Array.from({ length: width }, (_, i) => (rng.next() < 0.5 ? -1 : 1) * activateGrad(act, z[depth - 1][i]));
    for (let l = depth - 1; l >= 0; l--) {
      for (let i = 0; i < width; i++) for (let j = 0; j < width; j++) gradSq[l] += (delta[i] * a[l][j]) ** 2;
      if (l > 0) {
        const next = new Float64Array(width);
        for (let j = 0; j < width; j++) {
          let s = 0;
          for (let i = 0; i < width; i++) s += net.W[l][i * width + j] * delta[i];
          next[j] = s * activateGrad(act, z[l - 1][j]);
        }
        delta = next;
      }
    }
  }
  const N = batch * width;
  return {
    actStd: actSum.map((s, l) => Math.sqrt(Math.max(0, actSq[l] / N - (s / N) ** 2))),
    gradNorm: gradSq.map((s) => Math.sqrt(s / batch)),
  };
}

/* ------------------------- Optimisers on 2-D surfaces ------------------------ */

export interface Surface {
  label: string;
  f(x: number, y: number): number;
  grad(x: number, y: number): Vec2;
  xDomain: Vec2;
  yDomain: Vec2;
  minimum: Vec2;
  start: Vec2;
}

export type SurfaceId = 'bowl' | 'valley' | 'rosenbrock' | 'saddle' | 'bumpy';

export const SURFACES: Record<SurfaceId, Surface> = {
  bowl: { label: 'Round bowl', f: (x, y) => x * x + y * y, grad: (x, y) => [2 * x, 2 * y], xDomain: [-2, 2], yDomain: [-2, 2], minimum: [0, 0], start: [-1.6, 1.4] },
  valley: {
    label: 'Narrow valley',
    f: (x, y) => 0.1 * x * x + 2 * y * y,
    grad: (x, y) => [0.2 * x, 4 * y],
    xDomain: [-4, 4],
    yDomain: [-2, 2],
    minimum: [0, 0],
    start: [-3.5, 1.2],
  },
  rosenbrock: {
    label: 'Rosenbrock banana',
    f: (x, y) => (1 - x) ** 2 + 10 * (y - x * x) ** 2,
    grad: (x, y) => [-2 * (1 - x) - 40 * x * (y - x * x), 20 * (y - x * x)],
    xDomain: [-2, 2],
    yDomain: [-1, 3],
    minimum: [1, 1],
    start: [-1.5, 2.5],
  },
  saddle: {
    label: 'Saddle point',
    f: (x, y) => x * x - y * y + 0.25 * y ** 4,
    grad: (x, y) => [2 * x, -2 * y + y ** 3],
    xDomain: [-2, 2],
    yDomain: [-2, 2],
    minimum: [0, Math.SQRT2],
    start: [-1.8, 0.02],
  },
  bumpy: {
    label: 'Bumpy landscape',
    f: (x, y) => 0.5 * (x * x + y * y) - 0.8 * Math.cos(3 * x) * Math.cos(3 * y) + 0.8,
    grad: (x, y) => [x + 2.4 * Math.sin(3 * x) * Math.cos(3 * y), y + 2.4 * Math.cos(3 * x) * Math.sin(3 * y)],
    xDomain: [-2.5, 2.5],
    yDomain: [-2.5, 2.5],
    minimum: [0, 0],
    start: [-2.1, 1.9],
  },
};

export type Optimizer = 'sgd' | 'momentum' | 'rmsprop' | 'adam';

export const OPTIMIZER_LABELS: Record<Optimizer, string> = { sgd: 'Gradient descent', momentum: 'Momentum', rmsprop: 'RMSProp', adam: 'Adam' };

/** Run an optimiser from `start`. Returns the visited points; stops early if the path diverges. */
export function optimize(
  surface: Pick<Surface, 'grad'>,
  start: Vec2,
  opt: Optimizer,
  lr: number,
  steps: number,
  opts: { beta?: number; noise?: number; rng?: Random } = {},
): Vec2[] {
  const beta = opts.beta ?? 0.9;
  let [x, y] = start;
  let vx = 0;
  let vy = 0;
  let sx = 0;
  let sy = 0;
  const path: Vec2[] = [[x, y]];
  for (let t = 1; t <= steps; t++) {
    let [gx, gy] = surface.grad(x, y);
    if (opts.noise && opts.rng) {
      gx += opts.rng.normal(0, opts.noise);
      gy += opts.rng.normal(0, opts.noise);
    }
    if (opt === 'sgd') {
      x -= lr * gx;
      y -= lr * gy;
    } else if (opt === 'momentum') {
      vx = beta * vx + gx;
      vy = beta * vy + gy;
      x -= lr * vx;
      y -= lr * vy;
    } else if (opt === 'rmsprop') {
      sx = 0.9 * sx + 0.1 * gx * gx;
      sy = 0.9 * sy + 0.1 * gy * gy;
      x -= (lr * gx) / (Math.sqrt(sx) + 1e-8);
      y -= (lr * gy) / (Math.sqrt(sy) + 1e-8);
    } else {
      vx = 0.9 * vx + 0.1 * gx;
      vy = 0.9 * vy + 0.1 * gy;
      sx = 0.999 * sx + 0.001 * gx * gx;
      sy = 0.999 * sy + 0.001 * gy * gy;
      const mhx = vx / (1 - 0.9 ** t);
      const mhy = vy / (1 - 0.9 ** t);
      const shx = sx / (1 - 0.999 ** t);
      const shy = sy / (1 - 0.999 ** t);
      x -= (lr * mhx) / (Math.sqrt(shx) + 1e-8);
      y -= (lr * mhy) / (Math.sqrt(shy) + 1e-8);
    }
    if (!Number.isFinite(x) || !Number.isFinite(y) || Math.abs(x) > 1e4 || Math.abs(y) > 1e4) break;
    path.push([x, y]);
  }
  return path;
}

/* -------------------------------- Convolution ------------------------------- */

/** 2-D cross-correlation (what deep-learning libraries call convolution) with zero padding. */
export function conv2d(img: readonly number[][], kernel: readonly number[][], stride = 1, padding = 0): number[][] {
  const H = img.length;
  const W = img[0]?.length ?? 0;
  const k = kernel.length;
  const outH = Math.floor((H + 2 * padding - k) / stride) + 1;
  const outW = Math.floor((W + 2 * padding - k) / stride) + 1;
  const out: number[][] = [];
  for (let i = 0; i < outH; i++) {
    const row: number[] = [];
    for (let j = 0; j < outW; j++) {
      let s = 0;
      for (let u = 0; u < k; u++) {
        for (let v = 0; v < k; v++) {
          const r = i * stride + u - padding;
          const c = j * stride + v - padding;
          if (r >= 0 && r < H && c >= 0 && c < W) s += img[r][c] * kernel[u][v];
        }
      }
      row.push(s);
    }
    out.push(row);
  }
  return out;
}

/* ---------------------- A tiny graph for backprop by hand -------------------- */

export interface BackpropTrace {
  /** Forward values. */
  z: number;
  a: number;
  loss: number;
  /** Gradients of the loss. */
  dLda: number;
  dLdz: number;
  dLdw1: number;
  dLdw2: number;
  dLdb: number;
}

/** One neuron: z = w1·x1 + w2·x2 + b, a = σ(z), loss = (a − y)². Every intermediate value and gradient. */
export function neuronTrace(x1: number, x2: number, w1: number, w2: number, b: number, y: number): BackpropTrace {
  const z = w1 * x1 + w2 * x2 + b;
  const a = 1 / (1 + Math.exp(-z));
  const loss = (a - y) ** 2;
  const dLda = 2 * (a - y);
  const dLdz = dLda * a * (1 - a);
  return { z, a, loss, dLda, dLdz, dLdw1: dLdz * x1, dLdw2: dLdz * x2, dLdb: dLdz };
}
