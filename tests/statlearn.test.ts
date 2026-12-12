import { describe, expect, it } from 'vitest';
import { kaplanMeier, kmAt, kmMedian, kmSteps, logRank, naturalRoughness, naturalSplineRow, penalisedFit, truncatedPowerRow } from '@/lib/ml/statlearn';
import { Random } from '@/lib/random';
import { linspace } from '@/lib/stats';

describe('spline bases', () => {
  it('truncated-power basis has K + 4 columns and switches on at each knot', () => {
    const knots = [0.25, 0.5, 0.75];
    const row = truncatedPowerRow(0.6, knots);
    expect(row).toHaveLength(7);
    expect(row[4]).toBeCloseTo(0.35 ** 3);
    expect(row[6]).toBe(0);
  });

  it('natural splines are linear beyond the boundary knots', () => {
    const knots = linspace(0, 1, 6);
    expect(naturalSplineRow(0.3, knots)).toHaveLength(6);
    const second = (x: number, j: number) => naturalSplineRow(x + 0.01, knots)[j] - 2 * naturalSplineRow(x, knots)[j] + naturalSplineRow(x - 0.01, knots)[j];
    for (let j = 0; j < 6; j++) {
      expect(Math.abs(second(1.3, j))).toBeLessThan(1e-9);
      expect(Math.abs(second(-0.3, j))).toBeLessThan(1e-9);
    }
    expect(Math.abs(second(0.5, 3))).toBeGreaterThan(1e-6);
  });

  it('penalised fit: plain least squares without a penalty, a straight line under a huge roughness penalty', () => {
    const r = new Random(1);
    const xs = Array.from({ length: 80 }, () => r.next());
    const ys = xs.map((x) => Math.sin(6 * x) + r.normal(0, 0.1));
    const knots = linspace(0, 1, 8);
    const X = xs.map((x) => naturalSplineRow(x, knots));
    const free = penalisedFit(X, ys, 0, null);
    expect(free.df).toBeCloseTo(8, 3);
    const omega = naturalRoughness(knots);
    const stiff = penalisedFit(X, ys, 1e9, omega);
    expect(stiff.df).toBeCloseTo(2, 2);
    const mid = penalisedFit(X, ys, 1e-3, omega);
    expect(mid.df).toBeGreaterThan(2);
    expect(mid.df).toBeLessThan(8);
  });
});

describe('survival', () => {
  const times = [1, 2, 2, 3, 4, 5];
  const events = [true, true, false, true, false, true];

  it('Kaplan–Meier matches a hand calculation, with events before censorings at ties', () => {
    const km = kaplanMeier(times, events);
    expect(km.times).toEqual([1, 2, 3, 5]);
    expect(km.atRisk).toEqual([6, 5, 3, 1]);
    expect(km.surv[0]).toBeCloseTo(5 / 6);
    expect(km.surv[1]).toBeCloseTo(4 / 6);
    expect(km.surv[2]).toBeCloseTo(4 / 9);
    expect(km.surv[3]).toBe(0);
    expect(km.censored).toEqual([2, 4]);
    expect(kmAt(km, 2.5)).toBeCloseTo(4 / 6);
    expect(kmAt(km, 0.5)).toBe(1);
    expect(kmMedian(km)).toBe(3);
    const steps = kmSteps(km, 6);
    expect(steps[0]).toEqual([0, 1]);
    expect(steps[steps.length - 1]).toEqual([6, 0]);
  });

  it('median is null when the curve never reaches one half', () => {
    expect(kmMedian(kaplanMeier([1, 2, 3, 4], [true, false, false, false]))).toBeNull();
  });

  it('log-rank: no signal for identical groups, strong signal for very different ones', () => {
    const same = logRank({ times, events }, { times, events });
    expect(same.chi2).toBeCloseTo(0);
    const r = new Random(4);
    const draw = (rate: number) => Array.from({ length: 200 }, () => -Math.log(1 - r.next()) / rate);
    const a = draw(0.1);
    const b = draw(0.3);
    const test = logRank({ times: a, events: a.map(() => true) }, { times: b, events: b.map(() => true) });
    expect(test.p).toBeLessThan(1e-6);
    expect(test.observedA).toBeLessThan(test.expectedA);
  });
});
