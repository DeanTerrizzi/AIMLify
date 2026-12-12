import { describe, expect, it } from 'vitest';
import { energyCaptured, loraParams, lowRank, rankFor, svd } from '@/lib/ml/finetune';
import { Random } from '@/lib/random';

const randomMatrix = (m: number, n: number, seed: number) => {
  const r = new Random(seed);
  return Array.from({ length: m }, () => Array.from({ length: n }, () => r.normal()));
};

const maxDiff = (a: number[][], b: readonly (readonly number[])[]) => Math.max(...a.flatMap((row, i) => row.map((x, j) => Math.abs(x - b[i][j]))));

const gram = (M: number[][]) => {
  const p = M[0].length;
  return Array.from({ length: p }, (_, a) => Array.from({ length: p }, (_, b) => M.reduce((acc, row) => acc + row[a] * row[b], 0)));
};

const identity = (p: number) => Array.from({ length: p }, (_, i) => Array.from({ length: p }, (_, j) => (i === j ? 1 : 0)));

describe('svd', () => {
  it.each([
    [7, 5],
    [5, 7],
    [12, 12],
  ])('rebuilds a random %i × %i matrix from orthonormal factors', (m, n) => {
    const A = randomMatrix(m, n, m * 31 + n);
    const res = svd(A);
    const p = Math.min(m, n);
    expect(res.S).toHaveLength(p);
    expect(res.U).toHaveLength(m);
    expect(res.V).toHaveLength(n);
    for (let i = 1; i < p; i++) expect(res.S[i]).toBeLessThanOrEqual(res.S[i - 1]);
    expect(maxDiff(lowRank(res, p), A)).toBeLessThan(1e-9);
    expect(maxDiff(gram(res.U), identity(p))).toBeLessThan(1e-9);
    expect(maxDiff(gram(res.V), identity(p))).toBeLessThan(1e-9);
  });

  it('finds the singular values of a diagonal matrix', () => {
    const { S } = svd([
      [3, 0],
      [0, -5],
    ]);
    expect(S[0]).toBeCloseTo(5, 12);
    expect(S[1]).toBeCloseTo(3, 12);
  });

  it('sees that a sum of two outer products has rank two', () => {
    const r = new Random(4);
    const vec = (len: number) => Array.from({ length: len }, () => r.normal());
    const [u1, v1, u2, v2] = [vec(8), vec(6), vec(8), vec(6)];
    const A = u1.map((_, i) => v1.map((_, j) => u1[i] * v1[j] + 0.5 * u2[i] * v2[j]));
    const res = svd(A);
    expect(res.S[1]).toBeGreaterThan(1e-3);
    for (const s of res.S.slice(2)) expect(s).toBeLessThan(1e-9 * res.S[0]);
    expect(maxDiff(lowRank(res, 2), A)).toBeLessThan(1e-9);
    expect(rankFor(res.S, 0.999999)).toBe(2);
  });
});

describe('low-rank approximation', () => {
  it('leaves exactly the energy of the dropped singular values (Eckart–Young)', () => {
    const A = randomMatrix(10, 8, 9);
    const res = svd(A);
    const total = A.flat().reduce((acc, x) => acc + x * x, 0);
    for (const r of [1, 3, 6]) {
      const approx = lowRank(res, r);
      const missed = A.flatMap((row, i) => row.map((x, j) => (x - approx[i][j]) ** 2)).reduce((a, b) => a + b, 0);
      const dropped = res.S.slice(r).reduce((acc, s) => acc + s * s, 0);
      expect(missed).toBeCloseTo(dropped, 9);
      expect(energyCaptured(res.S, r)).toBeCloseTo(1 - dropped / total, 9);
    }
    expect(energyCaptured(res.S, 8)).toBeCloseTo(1, 12);
  });

  it('counts LoRA parameters', () => {
    expect(loraParams(4096, 4096, 16)).toBe(131072);
    expect(loraParams(4096, 1024, 8)).toBe(40960);
    expect(rankFor([2, 1, 1], 0.5)).toBe(1);
    expect(rankFor([2, 1, 1], 0.7)).toBe(2);
  });
});
