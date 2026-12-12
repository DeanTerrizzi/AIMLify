import { describe, expect, it } from 'vitest';
import { laplace, laplace95, laplacePdf, ratesAt, rrEpsilon, rrEstimate, rrEstimateSd, rrTruthProb, thresholdForSelection, thresholdForTpr } from '@/lib/ml/responsible';
import { Random } from '@/lib/random';
import { mean, std } from '@/lib/stats';

describe('group rates and thresholds', () => {
  const scores = [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1];
  const labels = [1, 1, 0, 1, 0, 1, 0, 0];

  it('counts selection, TPR, FPR, PPV and accuracy at a threshold', () => {
    const r = ratesAt(scores, labels, 0.6);
    expect(r.selection).toBe(0.5);
    expect(r.tpr).toBe(0.75);
    expect(r.fpr).toBe(0.25);
    expect(r.ppv).toBe(0.75);
    expect(r.accuracy).toBe(0.75);
    expect(r.base).toBe(0.5);
    expect(Number.isNaN(ratesAt(scores, labels, 2).ppv)).toBe(true);
  });

  it('finds the highest threshold reaching a selection rate or a TPR', () => {
    expect(thresholdForSelection(scores, 0.25)).toBe(0.8);
    expect(thresholdForSelection(scores, 0.3)).toBe(0.7);
    expect(thresholdForSelection(scores, 0)).toBe(Infinity);
    expect(thresholdForTpr(scores, labels, 0.5)).toBe(0.8);
    expect(thresholdForTpr(scores, labels, 0.75)).toBe(0.6);
    expect(ratesAt(scores, labels, thresholdForTpr(scores, labels, 0.6)).tpr).toBeGreaterThanOrEqual(0.6);
  });
});

describe('differential privacy helpers', () => {
  it('samples Laplace noise with the right centre and spread', () => {
    const r = new Random(3);
    const xs = Array.from({ length: 40000 }, () => laplace(r, 2));
    expect(Math.abs(mean(xs))).toBeLessThan(0.06);
    expect(std(xs)).toBeCloseTo(2 * Math.SQRT2, 1);
    const inside = xs.filter((x) => Math.abs(x) <= laplace95(2)).length / xs.length;
    expect(inside).toBeCloseTo(0.95, 2);
    expect(laplacePdf(1, 1, 0.5)).toBe(1);
  });

  it('randomised response: ε and truth probability are inverses, and the estimate is unbiased with the stated spread', () => {
    expect(rrEpsilon(rrTruthProb(1.3))).toBeCloseTo(1.3, 12);
    expect(rrEpsilon(0.5)).toBeCloseTo(Math.log(3), 12);
    const p = 0.5;
    expect(rrEstimate(0.3 * p + (1 - p) / 2, p)).toBeCloseTo(0.3, 12);
    const r = new Random(8);
    const n = 1000;
    const eps = 1;
    const q = rrTruthProb(eps);
    const estimates = Array.from({ length: 3000 }, () => {
      let yes = 0;
      for (let i = 0; i < n; i++) if (r.next() < q ? i < 300 : r.next() < 0.5) yes++;
      return rrEstimate(yes / n, q);
    });
    expect(mean(estimates)).toBeCloseTo(0.3, 2);
    expect(std(estimates) / rrEstimateSd(n, eps)).toBeCloseTo(1, 1);
  });
});
