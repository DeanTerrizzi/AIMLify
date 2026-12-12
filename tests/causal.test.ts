import { describe, expect, it } from 'vitest';
import { TRUE_DIRECT, TRUE_TOTAL, analysePaths, olsEffect, replicateEstimates, simulateScm, type DagVar } from '@/lib/ml/causal';
import { Random } from '@/lib/random';

const mean = (xs: number[]) => xs.reduce((s, x) => s + x, 0) / xs.length;
const sd = (xs: number[]) => {
  const m = mean(xs);
  return Math.sqrt(xs.reduce((s, x) => s + (x - m) ** 2, 0) / (xs.length - 1));
};
const estimates = (controls: DagVar[], hidden = false) => replicateEstimates(400, hidden, controls, 11, 300);

describe('causal DAG model', () => {
  it('has a total effect of 1 and a direct effect of 0.6', () => {
    expect(TRUE_TOTAL).toBeCloseTo(1, 12);
    expect(TRUE_DIRECT).toBeCloseTo(0.6, 12);
  });

  it('recovers the total effect when only the confounder is adjusted for', () => {
    expect(Math.abs(mean(estimates(['C'])) - TRUE_TOTAL)).toBeLessThan(0.03);
    // Adding causes of T or Y alone keeps the estimate unbiased.
    expect(Math.abs(mean(estimates(['C', 'P'])) - TRUE_TOTAL)).toBeLessThan(0.03);
    expect(Math.abs(mean(estimates(['C', 'Z'])) - TRUE_TOTAL)).toBeLessThan(0.04);
  });

  it('is biased by confounding, a blocked mediator and an adjusted collider', () => {
    // Without C: cov(T, Y) / var(T) = (2.28 + 0.8) / 2.28 ≈ 1.35.
    expect(mean(estimates([]))).toBeCloseTo(1.35, 1);
    expect(Math.abs(mean(estimates(['C', 'M'])) - TRUE_DIRECT)).toBeLessThan(0.03);
    expect(Math.abs(mean(estimates(['C', 'K'])) - TRUE_TOTAL)).toBeGreaterThan(0.2);
  });

  it('gains precision from a cause of Y and loses it to a cause of T', () => {
    const base = sd(estimates(['C']));
    expect(sd(estimates(['C', 'P']))).toBeLessThan(0.75 * base);
    expect(sd(estimates(['C', 'Z']))).toBeGreaterThan(1.15 * base);
  });

  it('amplifies hidden-confounder bias when a cause of T is adjusted for', () => {
    const biasC = mean(estimates(['C'], true)) - TRUE_TOTAL;
    const biasCZ = mean(estimates(['C', 'Z'], true)) - TRUE_TOTAL;
    // Theory: 0.8 / 2.28 ≈ 0.35 rising to 0.8 / 1.64 ≈ 0.49.
    expect(biasC).toBeGreaterThan(0.28);
    expect(biasCZ).toBeGreaterThan(biasC + 0.08);
  });

  it('reports standard errors that match the spread across samples', () => {
    const se = olsEffect(simulateScm(400, false, new Random(3)), ['C']).se;
    const spread = sd(estimates(['C']));
    expect(se / spread).toBeGreaterThan(0.85);
    expect(se / spread).toBeLessThan(1.15);
  });

  it('says which paths an adjustment set leaves open', () => {
    expect(analysePaths([], false)).toMatchObject({ open: ['T ← C → Y'], valid: false });
    expect(analysePaths(['C'], false)).toMatchObject({ open: [], valid: true });
    expect(analysePaths(['C', 'P', 'Z'], false).valid).toBe(true);
    expect(analysePaths(['C', 'M'], false)).toMatchObject({ blocksMediator: true, valid: false });
    expect(analysePaths(['C', 'K'], false)).toMatchObject({ open: ['T → K ← Y'], valid: false });
    expect(analysePaths(['C'], true)).toMatchObject({ open: ['T ← U → Y'], valid: false });
    expect(Object.values({ a: analysePaths([], false).reason, b: analysePaths(['C', 'K'], false).reason }).every((r) => r.length <= 20)).toBe(true);
  });
});
