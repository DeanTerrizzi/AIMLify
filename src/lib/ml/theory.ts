/**
 * Small, exact models behind the Backward Pass labs: gradient methods on a two-dimensional quadratic,
 * concentration bounds against simulated sample means, and kernel ridge regression in one dimension.
 */
import { Random } from '@/lib/random';
import { normCdf, normInv } from '@/lib/stats';

/* ------------------------------------------------------------------ convergence */

export type Method = 'gd' | 'heavy-ball' | 'nesterov' | 'sgd';

/** f(u, v) = ½(μu² + Lv²): u is the flat direction and v the steep one. μ = 1 and L = κ. */
export interface Quadratic {
  mu: number;
  L: number;
}

export interface Iterate {
  u: number;
  v: number;
  /** Loss gap f − f*, which is just f here because the minimum is 0 at the origin. */
  gap: number;
}

export interface RunOptions {
  /** Step size as a multiple of 1/L, for gradient descent and SGD. */
  stepTimesL: number;
  steps: number;
  /** Standard deviation of the noise added to each gradient coordinate in SGD. */
  noise: number;
  seed: number;
}

export const CONVERGENCE_START = { u: -1, v: 0.4 } as const;
/** Iterates are stopped once the gap passes this, so a diverging run doesn't overflow. */
const BLOWUP = 1e6;

export function quadratic(kappa: number): Quadratic {
  return { mu: 1, L: kappa };
}

export function lossGap(q: Quadratic, u: number, v: number): number {
  return 0.5 * (q.mu * u * u + q.L * v * v);
}

/** Polyak's tuned heavy-ball parameters for eigenvalues in [μ, L]. */
export function heavyBallParams(q: Quadratic): { eta: number; beta: number } {
  const sl = Math.sqrt(q.L);
  const sm = Math.sqrt(q.mu);
  const root = (sl - sm) / (sl + sm);
  return { eta: 4 / (sl + sm) ** 2, beta: root * root };
}

/** Nesterov's constant-momentum parameters for strongly convex functions: step 1/L, β = (√κ − 1)/(√κ + 1). */
export function nesterovParams(q: Quadratic): { eta: number; beta: number } {
  const rk = Math.sqrt(q.L / q.mu);
  return { eta: 1 / q.L, beta: (rk - 1) / (rk + 1) };
}

/**
 * The asymptotic factor by which each method shrinks the loss gap per step on this quadratic.
 * Gradient descent and SGD: the squared worst-direction factor max|1 − ηλ|². Heavy ball: ρ² with
 * ρ = (√κ − 1)/(√κ + 1). Nesterov: 1 − 1/√κ, its textbook rate. SGD only follows it down to its noise floor.
 */
export function rateFactor(q: Quadratic, method: Method, stepTimesL: number): number {
  const kappa = q.L / q.mu;
  if (method === 'heavy-ball') {
    const rho = (Math.sqrt(kappa) - 1) / (Math.sqrt(kappa) + 1);
    return rho * rho;
  }
  if (method === 'nesterov') return 1 - 1 / Math.sqrt(kappa);
  const eta = stepTimesL / q.L;
  const c = Math.max(Math.abs(1 - eta * q.mu), Math.abs(1 - eta * q.L));
  return c * c;
}

/** Long-run average loss gap of SGD with a constant step: Σ ησ² / (2(2 − ηλ)) over both directions. */
export function sgdNoiseFloor(q: Quadratic, stepTimesL: number, noise: number): number {
  const eta = stepTimesL / q.L;
  return [q.mu, q.L].reduce((acc, lam) => acc + (eta * noise * noise) / (2 * (2 - eta * lam)), 0);
}

/** Runs one method from the standard starting point and returns every iterate, stopping early if it blows up. */
export function runMethod(q: Quadratic, method: Method, opts: RunOptions): Iterate[] {
  const rng = new Random(opts.seed);
  let u: number = CONVERGENCE_START.u;
  let v: number = CONVERGENCE_START.v;
  let pu = u;
  let pv = v;
  const out: Iterate[] = [{ u, v, gap: lossGap(q, u, v) }];
  const gd = opts.stepTimesL / q.L;
  const hb = heavyBallParams(q);
  const nest = nesterovParams(q);
  for (let t = 0; t < opts.steps; t++) {
    let nu: number;
    let nv: number;
    if (method === 'gd' || method === 'sgd') {
      const noisy = method === 'sgd';
      const gu = q.mu * u + (noisy ? opts.noise * rng.normal() : 0);
      const gv = q.L * v + (noisy ? opts.noise * rng.normal() : 0);
      nu = u - gd * gu;
      nv = v - gd * gv;
    } else if (method === 'heavy-ball') {
      nu = u - hb.eta * q.mu * u + hb.beta * (u - pu);
      nv = v - hb.eta * q.L * v + hb.beta * (v - pv);
    } else {
      const yu = u + nest.beta * (u - pu);
      const yv = v + nest.beta * (v - pv);
      nu = yu - nest.eta * q.mu * yu;
      nv = yv - nest.eta * q.L * yv;
    }
    pu = u;
    pv = v;
    u = nu;
    v = nv;
    const gap = lossGap(q, u, v);
    out.push({ u, v, gap });
    if (!Number.isFinite(gap) || gap > BLOWUP) break;
  }
  return out;
}

/** The first step at which the gap falls to `fraction` of its starting value, or null if it never does. */
export function stepsToReach(run: readonly Iterate[], fraction: number): number | null {
  const target = run[0].gap * fraction;
  const t = run.findIndex((it) => it.gap <= target);
  return t < 0 ? null : t;
}

/* ---------------------------------------------------------------- concentration */

export type Dist = 'coin' | 'rare' | 'uniform' | 'exponential';
export type BoundKind = 'chebyshev' | 'hoeffding' | 'bernstein' | 'normal';

export interface DistInfo {
  label: string;
  mean: number;
  variance: number;
  /** The range [a, b] for bounded variables; null for unbounded ones, where Hoeffding and Bernstein don't apply. */
  range: [number, number] | null;
  /** A bound M on |X − μ|, for Bernstein. */
  maxDeviation: number | null;
  /** The accuracy ±t used for the sample-size comparison. */
  accuracy: number;
  /** True when the sample mean only takes values k/n. */
  discrete: boolean;
  sample(rng: Random): number;
}

export const DISTS: Record<Dist, DistInfo> = {
  coin: { label: 'Fair coin', mean: 0.5, variance: 0.25, range: [0, 1], maxDeviation: 0.5, accuracy: 0.05, discrete: true, sample: (r) => (r.next() < 0.5 ? 1 : 0) },
  rare: { label: 'Rare event', mean: 0.05, variance: 0.05 * 0.95, range: [0, 1], maxDeviation: 0.95, accuracy: 0.02, discrete: true, sample: (r) => (r.next() < 0.05 ? 1 : 0) },
  uniform: { label: 'Uniform', mean: 0.5, variance: 1 / 12, range: [0, 1], maxDeviation: 0.5, accuracy: 0.05, discrete: false, sample: (r) => r.next() },
  exponential: { label: 'Exponential', mean: 1, variance: 1, range: null, maxDeviation: null, accuracy: 0.1, discrete: false, sample: (r) => -Math.log(1 - r.next()) },
};

/** Draws `reps` sample means, each of `n` independent draws. */
export function sampleMeans(dist: DistInfo, n: number, reps: number, rng: Random): Float64Array {
  const out = new Float64Array(reps);
  for (let r = 0; r < reps; r++) {
    let s = 0;
    for (let i = 0; i < n; i++) s += dist.sample(rng);
    out[r] = s / n;
  }
  return out;
}

/** Fraction of sample means at least t away from the true mean. A small tolerance keeps exact lattice points in. */
export function empiricalTail(means: ArrayLike<number>, mu: number, t: number): number {
  let count = 0;
  for (let i = 0; i < means.length; i++) if (Math.abs(means[i] - mu) >= t - 1e-12) count += 1;
  return count / means.length;
}

/** Upper bound on P(|X̄ₙ − μ| ≥ t), capped at 1, or null if the bound doesn't apply to this distribution. */
export function tailBound(kind: BoundKind, dist: DistInfo, n: number, t: number): number | null {
  if (t <= 0) return 1;
  const v = dist.variance;
  let p: number;
  if (kind === 'chebyshev') p = v / (n * t * t);
  else if (kind === 'normal') p = 2 * (1 - normCdf((t * Math.sqrt(n)) / Math.sqrt(v)));
  else if (!dist.range || dist.maxDeviation === null) return null;
  else if (kind === 'hoeffding') p = 2 * Math.exp((-2 * n * t * t) / (dist.range[1] - dist.range[0]) ** 2);
  else p = 2 * Math.exp((-n * t * t) / (2 * (v + (dist.maxDeviation * t) / 3)));
  return Math.min(1, p);
}

/**
 * Samples needed for the mean to be within ±t with probability at least 1 − δ, by each bound.
 * "normal" is the central-limit approximation rather than a guarantee.
 */
export function samplesNeeded(kind: BoundKind, dist: DistInfo, t: number, delta: number): number | null {
  const v = dist.variance;
  if (kind === 'chebyshev') return Math.ceil(v / (delta * t * t));
  if (kind === 'normal') return Math.ceil(((normInv(1 - delta / 2) * Math.sqrt(v)) / t) ** 2);
  if (!dist.range || dist.maxDeviation === null) return null;
  const log = Math.log(2 / delta);
  if (kind === 'hoeffding') return Math.ceil(((dist.range[1] - dist.range[0]) ** 2 * log) / (2 * t * t));
  return Math.ceil((2 * (v + (dist.maxDeviation * t) / 3) * log) / (t * t));
}

/* -------------------------------------------------------------------- kernels */

export type KernelKind = 'gaussian' | 'laplace';

export function kernel(kind: KernelKind, a: number, b: number, ell: number): number {
  const d = Math.abs(a - b);
  return kind === 'gaussian' ? Math.exp(-(d * d) / (2 * ell * ell)) : Math.exp(-d / ell);
}

export function gram(kind: KernelKind, xs: readonly number[], ell: number): number[][] {
  return xs.map((a) => xs.map((b) => kernel(kind, a, b, ell)));
}

/**
 * Eigen-decomposition of a symmetric matrix by cyclic Jacobi rotations. Returns the eigenvalues in
 * descending order with the matching eigenvectors as columns of `vectors`.
 */
export function symmetricEigen(A: readonly (readonly number[])[]): { values: number[]; vectors: number[][] } {
  const n = A.length;
  const a = A.map((row) => [...row]);
  const V: number[][] = Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 60; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-24) break;
    for (let p = 0; p < n - 1; p++) {
      for (let q = p + 1; q < n; q++) {
        const apq = a[p][q];
        if (Math.abs(apq) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * apq);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1);
        const s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p];
          const akq = a[k][q];
          a[k][p] = c * akp - s * akq;
          a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k];
          const aqk = a[q][k];
          a[p][k] = c * apk - s * aqk;
          a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = V[k][p];
          const vkq = V[k][q];
          V[k][p] = c * vkp - s * vkq;
          V[k][q] = s * vkp + c * vkq;
        }
      }
    }
  }
  const order = Array.from({ length: n }, (_, i) => i).sort((i, j) => a[j][j] - a[i][i]);
  return { values: order.map((i) => a[i][i]), vectors: V.map((row) => order.map((i) => row[i])) };
}

export interface KRRFit {
  xs: number[];
  alpha: number[];
  /** Gram eigenvalues, largest first, clipped at 0 to remove rounding noise. */
  eigenvalues: number[];
  /** n·λ, the threshold the eigenvalues are compared with. */
  shrink: number;
  df: number;
  rkhsNorm: number;
  predict(x: number): number;
}

/** Kernel ridge regression: α = (K + nλI)⁻¹y, computed through the eigen-decomposition of K. */
export function fitKRR(kind: KernelKind, xs: readonly number[], ys: readonly number[], ell: number, lambda: number): KRRFit {
  const n = xs.length;
  const K = gram(kind, xs, ell);
  const { values, vectors } = symmetricEigen(K);
  const mus = values.map((m) => Math.max(0, m));
  const shrink = n * lambda;
  const proj = mus.map((_, i) => xs.reduce((acc, _x, k) => acc + vectors[k][i] * ys[k], 0));
  const alpha = xs.map((_, k) => mus.reduce((acc, m, i) => acc + (vectors[k][i] * proj[i]) / (m + shrink), 0));
  const df = mus.reduce((acc, m) => acc + m / (m + shrink), 0);
  const norm2 = mus.reduce((acc, m, i) => acc + (m * proj[i] * proj[i]) / (m + shrink) ** 2, 0);
  const pts = [...xs];
  return {
    xs: pts,
    alpha,
    eigenvalues: mus,
    shrink,
    df,
    rkhsNorm: Math.sqrt(Math.max(0, norm2)),
    predict: (x) => pts.reduce((acc, xi, i) => acc + alpha[i] * kernel(kind, xi, x, ell), 0),
  };
}

export const KRR_TRUTH = (x: number) => Math.sin(2 * Math.PI * x);
export const KRR_NOISE = 0.3;

/** n noisy samples of the true curve at random points in [0, 1], sorted by x. */
export function krrData(n: number, rng: Random): { xs: number[]; ys: number[] } {
  const xs = Array.from({ length: n }, () => rng.next()).sort((a, b) => a - b);
  return { xs, ys: xs.map((x) => KRR_TRUTH(x) + KRR_NOISE * rng.normal()) };
}

export function rmse(errors: readonly number[]): number {
  return Math.sqrt(errors.reduce((acc, e) => acc + e * e, 0) / errors.length);
}

/** Root-mean-square distance between the fit and the true curve on an even grid over [0, 1]. */
export function testRmse(fit: KRRFit, points = 201): number {
  return rmse(Array.from({ length: points }, (_, i) => fit.predict(i / (points - 1)) - KRR_TRUTH(i / (points - 1))));
}
