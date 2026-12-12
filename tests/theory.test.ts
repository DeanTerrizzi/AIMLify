import { describe, expect, test } from 'vitest';
import { invert } from '../src/lib/mathx';
import {
  DISTS,
  KRR_TRUTH,
  empiricalTail,
  fitKRR,
  gram,
  krrData,
  quadratic,
  rateFactor,
  runMethod,
  sampleMeans,
  samplesNeeded,
  sgdNoiseFloor,
  stepsToReach,
  symmetricEigen,
  tailBound,
  testRmse,
  type BoundKind,
  type Dist,
} from '../src/lib/ml/theory';
import { Random } from '../src/lib/random';

const run = (kappa: number, method: Parameters<typeof runMethod>[1], stepTimesL = 1, steps = 400, noise = 0, seed = 1) =>
  runMethod(quadratic(kappa), method, { stepTimesL, steps, noise, seed });

describe('gradient methods on a quadratic', () => {
  test('a step of 1/L clears the steep direction and then shrinks the gap by (1 − 1/κ)² per step', () => {
    const it = run(10, 'gd', 1, 30);
    expect(Math.abs(it[1].v)).toBeLessThan(1e-12);
    for (let t = 2; t <= 30; t++) expect(it[t].gap / it[t - 1].gap).toBeCloseTo(rateFactor(quadratic(10), 'gd', 1), 10);
  });

  test('steps above 2/L diverge', () => {
    const it = run(100, 'gd', 2.1, 400);
    expect(it[it.length - 1].gap).toBeGreaterThan(it[0].gap * 1e3);
    expect(rateFactor(quadratic(100), 'gd', 2.1)).toBeGreaterThan(1);
  });

  test('the best fixed step 2/(L + μ) has rate ((κ − 1)/(κ + 1))²', () => {
    const kappa = 100;
    const best = (2 * kappa) / (kappa + 1);
    expect(rateFactor(quadratic(kappa), 'gd', best)).toBeCloseTo(((kappa - 1) / (kappa + 1)) ** 2, 12);
    expect(rateFactor(quadratic(kappa), 'gd', best)).toBeLessThan(rateFactor(quadratic(kappa), 'gd', 1));
  });

  test('momentum needs about √κ times fewer steps than gradient descent', () => {
    const kappa = 100;
    const gd = stepsToReach(run(kappa, 'gd', (2 * kappa) / (kappa + 1), 2000), 1e-6);
    const hb = stepsToReach(run(kappa, 'heavy-ball', 1, 2000), 1e-6);
    const nest = stepsToReach(run(kappa, 'nesterov', 1, 2000), 1e-6);
    expect(gd).not.toBeNull();
    expect(hb).not.toBeNull();
    expect(nest).not.toBeNull();
    expect(hb!).toBeLessThan(gd! / 4);
    expect(nest!).toBeLessThan(gd! / 4);
    const hb1000 = stepsToReach(run(1000, 'heavy-ball', 1, 4000), 1e-6)!;
    expect(hb1000 / hb!).toBeGreaterThan(2);
    expect(hb1000 / hb!).toBeLessThan(5);
  });

  test('SGD with a constant step settles at its predicted noise floor', () => {
    const q = quadratic(10);
    const it = runMethod(q, 'sgd', { stepTimesL: 0.5, steps: 40000, noise: 0.5, seed: 3 });
    const tail = it.slice(5000);
    const avg = tail.reduce((acc, x) => acc + x.gap, 0) / tail.length;
    expect(avg / sgdNoiseFloor(q, 0.5, 0.5)).toBeGreaterThan(0.85);
    expect(avg / sgdNoiseFloor(q, 0.5, 0.5)).toBeLessThan(1.15);
    expect(sgdNoiseFloor(q, 0.25, 0.5)).toBeLessThan(sgdNoiseFloor(q, 0.5, 0.5));
  });
});

describe('concentration bounds', () => {
  test('sample means have the right mean and variance', () => {
    for (const d of ['coin', 'rare', 'uniform', 'exponential'] as Dist[]) {
      const info = DISTS[d];
      const m = sampleMeans(info, 20, 20000, new Random(5));
      const mean = m.reduce((a, b) => a + b, 0) / m.length;
      const variance = m.reduce((a, b) => a + (b - mean) ** 2, 0) / m.length;
      expect(Math.abs(mean - info.mean)).toBeLessThan(0.01 * Math.max(1, info.mean) + 3 * Math.sqrt(info.variance / 20 / 20000));
      expect(variance / (info.variance / 20)).toBeGreaterThan(0.9);
      expect(variance / (info.variance / 20)).toBeLessThan(1.1);
    }
  });

  test('every bound sits above the simulated tail where it applies', () => {
    for (const d of ['coin', 'rare', 'uniform'] as Dist[]) {
      const info = DISTS[d];
      const n = 50;
      const m = sampleMeans(info, n, 20000, new Random(8));
      const sd = Math.sqrt(info.variance / n);
      for (const k of [0.5, 1, 2, 3]) {
        const t = k * sd;
        const actual = empiricalTail(m, info.mean, t);
        for (const kind of ['chebyshev', 'hoeffding', 'bernstein'] as BoundKind[]) expect(tailBound(kind, info, n, t)!).toBeGreaterThanOrEqual(actual - 0.01);
      }
    }
    expect(tailBound('hoeffding', DISTS.exponential, 50, 0.1)).toBeNull();
    expect(tailBound('chebyshev', DISTS.exponential, 50, 0.1)).not.toBeNull();
  });

  test('sample sizes match the lesson', () => {
    const coin = DISTS.coin;
    expect(samplesNeeded('hoeffding', coin, 0.01, 0.05)).toBe(18445);
    expect(samplesNeeded('chebyshev', coin, 0.05, 0.05)).toBe(2000);
    expect(samplesNeeded('normal', coin, 0.05, 0.05)).toBe(385);
    const rare = DISTS.rare;
    expect(samplesNeeded('bernstein', rare, 0.02, 0.05)!).toBeLessThan(samplesNeeded('hoeffding', rare, 0.02, 0.05)! / 4);
    expect(samplesNeeded('bernstein', DISTS.exponential, 0.1, 0.05)).toBeNull();
  });
});

describe('kernel ridge regression', () => {
  test('the Jacobi eigen-decomposition rebuilds the matrix', () => {
    const A = [
      [4, 1, 0.5],
      [1, 3, 0.2],
      [0.5, 0.2, 1],
    ];
    const { values, vectors } = symmetricEigen(A);
    expect(values[0]).toBeGreaterThanOrEqual(values[1]);
    expect(values[1]).toBeGreaterThanOrEqual(values[2]);
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const rebuilt = values.reduce((acc, lam, k) => acc + vectors[i][k] * lam * vectors[j][k], 0);
        const ortho = vectors.reduce((acc, row) => acc + row[i] * row[j], 0);
        expect(rebuilt).toBeCloseTo(A[i][j], 10);
        expect(ortho).toBeCloseTo(i === j ? 1 : 0, 10);
      }
    }
    expect(symmetricEigen([[2, 1], [1, 2]]).values.map((v) => +v.toFixed(10))).toEqual([3, 1]);
  });

  test('α solves (K + nλI)α = y, and the norm and degrees of freedom are consistent', () => {
    const { xs, ys } = krrData(25, new Random(4));
    const lambda = 1e-3;
    const fit = fitKRR('gaussian', xs, ys, 0.1, lambda);
    const K = gram('gaussian', xs, 0.1);
    const inv = invert(K.map((row, i) => row.map((k, j) => k + (i === j ? xs.length * lambda : 0))))!;
    xs.forEach((_, i) => expect(fit.alpha[i]).toBeCloseTo(inv[i].reduce((acc, v, j) => acc + v * ys[j], 0), 6));
    const quad = fit.alpha.reduce((acc, a, i) => acc + a * K[i].reduce((s, k, j) => s + k * fit.alpha[j], 0), 0);
    expect(fit.rkhsNorm).toBeCloseTo(Math.sqrt(quad), 6);
    expect(fit.df).toBeGreaterThan(0);
    expect(fit.df).toBeLessThan(xs.length);
    expect(fitKRR('gaussian', xs, ys, 0.1, 1e-1).df).toBeLessThan(fit.df);
  });

  test('a tiny λ with a full-rank kernel interpolates the data', () => {
    const { xs, ys } = krrData(30, new Random(6));
    const fit = fitKRR('laplace', xs, ys, 0.1, 1e-9);
    xs.forEach((x, i) => expect(Math.abs(fit.predict(x) - ys[i])).toBeLessThan(1e-3));
    expect(fit.df).toBeGreaterThan(29.5);
  });

  test('a sensible length-scale and λ beat both extremes', () => {
    let good = 0;
    let spiky = 0;
    let stiff = 0;
    for (let seed = 1; seed <= 5; seed++) {
      const { xs, ys } = krrData(30, new Random(seed));
      good += testRmse(fitKRR('gaussian', xs, ys, 0.1, 1e-3));
      spiky += testRmse(fitKRR('gaussian', xs, ys, 0.02, 1e-6));
      stiff += testRmse(fitKRR('gaussian', xs, ys, 0.1, 1e-1));
    }
    expect(good).toBeLessThan(spiky);
    expect(good).toBeLessThan(stiff);
    expect(good / 5).toBeLessThan(0.2);
    expect(KRR_TRUTH(0.25)).toBeCloseTo(1, 12);
  });

  test('smooth kernels have faster-decaying spectra', () => {
    const { xs } = krrData(30, new Random(2));
    const g = symmetricEigen(gram('gaussian', xs, 0.2)).values;
    const l = symmetricEigen(gram('laplace', xs, 0.2)).values;
    expect(g[9] / g[0]).toBeLessThan(1e-3);
    expect(l[9] / l[0]).toBeGreaterThan(1e-2);
  });
});
